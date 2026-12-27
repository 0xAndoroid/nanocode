use std::time::Duration;

use nanocode_http::Url;
use nanocode_tempo::{
    SigningKey, U256,
    abi::{self, Token},
    base64, hex, sha256,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    ACCOUNT_KEYCHAIN_ADDRESS, CHAIN_ID, CONFIGURABLE, Fault, MACH, Owner, Wallet, YEAR, keys, lock,
    random, read, save, tx,
};
use crate::tempo_id::{self, CLIENT_ID, TEMPO_ID_URL};

const WALLET_URL: &str = "https://wallet.tempo.xyz";
const GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const GUEST_LIFETIME: u64 = 300;
const SLOW_DOWN: u64 = 5;

#[derive(Deserialize)]
pub struct Approval {
    pub verification_uri_complete: String,
    pub user_code: String,
    device_code: String,
    interval: u64,
    expires_in: u64,
}

pub(super) fn field<'a>(value: &'a Value, name: &str) -> Result<&'a str, Fault> {
    value[name]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Fault::config(format!("missing {name} in wallet response")))
}

fn refused(value: &Value) -> Fault {
    let code = value
        .get("reason")
        .or_else(|| value.get("error"))
        .and_then(Value::as_str)
        .unwrap_or("unexpected_response");
    let detail = value["error_description"]
        .as_str()
        .unwrap_or("request failed");
    Fault::http(format!("Tempo {code}: {detail}"))
}

async fn post(origin: &str, path: &str, body: Value) -> Result<(u16, Value), Fault> {
    let response = nanocode_http::client()
        .post(format!("{origin}{path}"))
        .header(nanocode_http::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send()
        .await
        .map(nanocode_http::decode_flate_response)
        .map_err(|error| Fault::http(error.to_string()))?;
    let status = response.status().as_u16();
    let bytes = response
        .bytes()
        .await
        .map_err(|error| Fault::http(error.to_string()))?;
    Ok((status, serde_json::from_slice(&bytes)?))
}

async fn form(path: &str, pairs: &[(&str, &str)]) -> Result<(u16, Value), Fault> {
    let url = Url::parse(&format!("{TEMPO_ID_URL}{path}"))
        .map_err(|error| Fault::config(error.to_string()))?;
    let (status, body) = tempo_id::post(url, pairs)
        .await
        .map_err(|error| Fault::http(error.to_string()))?;
    Ok((status, serde_json::from_str(&body)?))
}

fn approval(origin: &str, (status, value): (u16, Value)) -> Result<Approval, Fault> {
    if status != 200 {
        return Err(refused(&value));
    }
    let code: Approval = serde_json::from_value(value)?;
    let link = Url::parse(&code.verification_uri_complete)
        .map_err(|error| Fault::config(error.to_string()))?;
    if link.origin().ascii_serialization() != origin
        || code.interval == 0
        || code.user_code.is_empty()
    {
        return Err(Fault::config(
            "invalid wallet approval link or polling interval",
        ));
    }
    Ok(code)
}

impl Wallet {
    pub(super) fn guest(&self) -> Result<SigningKey, Fault> {
        self.root()?
            .ok_or_else(|| Fault::config("a passkey already owns this wallet"))
    }

    pub(super) fn public_key(&self) -> Result<String, Fault> {
        let key = self.guest()?;
        let (x, y) = key.public_key();
        Ok(format!("0x04{}{}", hex::encode(x), hex::encode(y)))
    }

    pub async fn funding(&self, amount: Option<&str>) -> Result<String, Fault> {
        if self.pending() {
            return Err(Fault::config(
                "run /wallet 2fa to finish the wallet upgrade first",
            ));
        }
        if self.protected() {
            let mut url =
                Url::parse(WALLET_URL).map_err(|error| Fault::config(error.to_string()))?;
            url.set_path("/agent");
            url.query_pairs_mut()
                .append_pair("action", "fund")
                .append_pair("intent", "mach")
                .append_pair("address", &self.stored.account)
                .append_pair("chainId", &CHAIN_ID.to_string());
            if let Some(amount) = amount {
                url.query_pairs_mut().append_pair("amount", amount);
            }
            return Ok(url.to_string());
        }
        let exp = keys::unix_now() + GUEST_LIFETIME;
        let checkout = base64::encode_url(random()?);
        let message = format!(
            "tempo-id:guest\nchain_id={CHAIN_ID}\ncheckout={checkout}\nclient_id={CLIENT_ID}\nexp={exp}\nredirect_uri="
        );
        let signature = self.guest()?.sign_prehash(&sha256(message.as_bytes()))?;
        let request = base64::encode_url(
            json!({
                "chain_id": CHAIN_ID, "checkout": checkout, "client_id": CLIENT_ID,
                "exp": exp, "public_key": self.public_key()?, "redirect_uri": "",
                "signature": hex::encode_prefixed([signature.r, signature.s].concat()),
            })
            .to_string(),
        );
        let reply = form(
            "/device/code",
            &[
                ("client_id", CLIENT_ID),
                ("chain_id", &CHAIN_ID.to_string()),
                ("device", "nanocode"),
                ("guest_request", &request),
                ("funding_hint", amount.unwrap_or("5")),
                ("funding_token", &format!("{MACH:#x}")),
            ],
        )
        .await?;
        Ok(approval(TEMPO_ID_URL, reply)?.verification_uri_complete)
    }

    async fn persist(&mut self, owner: Owner) -> Result<(), Fault> {
        let path = self.path.clone();
        let mut stored = self.stored.clone();
        stored.owner = owner;
        self.stored = nanocode_platform::spawn_blocking(move || {
            save(&path, &stored)?;
            Ok::<_, Fault>(stored)
        })
        .await
        .map_err(|error| Fault::Io(error.to_string()))??;
        Ok(())
    }

    async fn reconcile(&mut self) -> Result<(), Fault> {
        let Owner::Pending {
            secret,
            commitment,
            valid_before,
            expiry,
        } = self.stored.owner
        else {
            return Ok(());
        };
        let rpc = Self::rpc()?;
        let call = abi::call(
            "getConfigCommitment(address)",
            &[Token::Address(self.account)],
        );
        let actual = read(&rpc, CONFIGURABLE, call).await?;
        if actual == [0; 32] && keys::unix_now() > valid_before {
            return self.persist(Owner::Guest { secret }).await;
        }
        if actual != commitment {
            return Err(Fault::config(
                "passkey ownership not confirmed. Run /wallet 2fa to check again",
            ));
        }
        let key = self.access_key();
        let info = tx::get_key(&rpc, self.account, key)
            .await
            .map_err(|error| Fault::http(error.to_string()))?;
        if info.key_id != key
            || info.is_revoked
            || !info.enforce_limits
            || info.expiry != expiry
            || info.signature_type != 0
        {
            return Err(Fault::config(
                "passkey owner changed but the expected limited key is missing",
            ));
        }
        self.persist(Owner::Passkey { expiry }).await
    }

    pub async fn protect(&mut self, prompt: impl FnOnce(&Approval)) -> Result<(), Fault> {
        let path = self.path.clone();
        let (_guard, current) = nanocode_platform::spawn_blocking(move || {
            let guard = lock(&path)?;
            Ok::<_, Fault>((guard, Self::open_at(path)?.0))
        })
        .await
        .map_err(|error| Fault::Io(error.to_string()))??;
        if current.account != self.account || current.access_key() != self.access_key() {
            return Err(Fault::config("wallet changed before the upgrade"));
        }
        *self = current;
        self.reconcile().await?;
        if self.protected() {
            return Ok(());
        }
        let expiry = keys::unix_now() + YEAR;
        let claim = base64::encode_url(self.claim(expiry)?.to_string());
        let reply = form(
            "/device/code",
            &[
                ("client_id", CLIENT_ID),
                ("device", "nanocode"),
                ("scope", "openid"),
                ("claim", &claim),
            ],
        )
        .await?;
        let code = approval(TEMPO_ID_URL, reply)?;
        prompt(&code);
        let deadline = keys::unix_now().saturating_add(code.expires_in);
        let mut wait = code.interval;
        while keys::unix_now().saturating_add(wait) < deadline {
            nanocode_platform::sleep(Duration::from_secs(wait)).await;
            let (status, body) = form(
                "/oauth2/token",
                &[
                    ("client_id", CLIENT_ID),
                    ("grant_type", GRANT),
                    ("device_code", &code.device_code),
                ],
            )
            .await?;
            match body["error"].as_str() {
                Some("authorization_pending") => {}
                Some("slow_down") => wait = wait.saturating_add(SLOW_DOWN),
                Some("claim_pending") if !self.pending() => {
                    self.submit(&body["claim"], expiry).await?;
                    self.reconcile().await?;
                    if !self.protected() {
                        return Err(Fault::config("wallet upgrade expired without confirmation"));
                    }
                    return Ok(());
                }
                _ if status == 200 => {
                    return Err(Fault::config("Tempo ID returned no claim to sign"));
                }
                _ => return Err(refused(&body)),
            }
        }
        Err(Fault::config(
            "wallet approval expired. Run /wallet 2fa again",
        ))
    }

    async fn submit(&mut self, pending: &Value, expiry: u64) -> Result<(), Fault> {
        let Owner::Guest { secret } = self.stored.owner else {
            return Err(Fault::config("wallet upgrade already started"));
        };
        let id = field(pending, "id")?;
        let verified = self.verify(pending, expiry)?;
        self.persist(Owner::Pending {
            secret,
            expiry,
            commitment: verified.commitment,
            valid_before: verified.valid_before,
        })
        .await?;
        let (status, result) = post(
            TEMPO_ID_URL,
            "/v1/account/claim",
            json!({ "id": id, "signature": verified.signature }),
        )
        .await?;
        if status != 200 {
            return Err(refused(&result));
        }
        if field(&result, "account")?.parse::<nanocode_tempo::Address>()? != self.account
            || result["chain_id"] != CHAIN_ID
            || field(&result["access_key"], "address")?.parse::<nanocode_tempo::Address>()?
                != self.access_key()
            || result["access_key"]["expiry"] != expiry
        {
            return Err(Fault::config(
                "Tempo ID confirmed different wallet upgrade terms",
            ));
        }
        Ok(())
    }

    pub async fn update_limit(
        &self,
        amount: u128,
        prompt: impl FnOnce(&Approval),
    ) -> Result<(), Fault> {
        if !self.protected() || amount == 0 {
            return Err(Fault::config(
                "use /wallet 2fa before setting a positive MACH limit",
            ));
        }
        let verifier = base64::encode_url(random()?);
        let challenge = base64::encode_url(sha256(verifier.as_bytes()));
        let data = abi::call(
            "updateSpendingLimit(address,address,uint256)",
            &[
                Token::Address(self.access_key()),
                Token::Address(MACH),
                Token::Uint(U256::from_u128(amount)),
            ],
        );
        let request = json!({
            "code_challenge": challenge, "code_challenge_method": "S256",
            "message": { "type": "rpc-requests", "payload": [{
                "id": 1, "jsonrpc": "2.0", "method": "eth_sendTransactionSync",
                "context": { "chainId": CHAIN_ID, "account": self.stored.account },
                "params": [{ "feePayer": true, "from": self.stored.account, "chainId": format!("{CHAIN_ID:#x}"),
                    "to": format!("{ACCOUNT_KEYCHAIN_ADDRESS:#x}"), "data": hex::encode_prefixed(data) }],
            }]},
            "meta": { "name": "nanocode" },
        });
        let code = approval(
            WALLET_URL,
            post(WALLET_URL, "/api/auth/device/register", request).await?,
        )?;
        prompt(&code);
        let mut wait = code.interval;
        let deadline = keys::unix_now().saturating_add(code.expires_in);
        while keys::unix_now().saturating_add(wait) < deadline {
            nanocode_platform::sleep(Duration::from_secs(wait)).await;
            let (status, body) = post(
                WALLET_URL,
                "/api/auth/device/token",
                json!({
                    "code_verifier": verifier, "device_code": code.device_code, "grant_type": GRANT,
                }),
            )
            .await?;
            match body["error"].as_str() {
                Some("authorization_pending") => {}
                Some("slow_down") => wait = wait.saturating_add(SLOW_DOWN),
                _ if status == 200 => return self.confirm_update(&body, amount).await,
                _ => return Err(refused(&body)),
            }
        }
        Err(Fault::config(
            "wallet approval expired. Run /wallet to check the current allowance",
        ))
    }

    async fn confirm_update(&self, body: &Value, amount: u128) -> Result<(), Fault> {
        let response = &body["payload"][0];
        let receipt = &response["result"];
        if body["type"] != "rpc-responses"
            || response["id"] != 1
            || receipt["status"] != "0x1"
            || field(receipt, "from")?.parse::<nanocode_tempo::Address>()? != self.account
        {
            return Err(Fault::config(
                "wallet did not confirm the limit change. Check /wallet",
            ));
        }
        if !self
            .allowance()
            .await?
            .is_some_and(|limit| limit.remaining == U256::from_u128(amount))
        {
            return Err(Fault::config(
                "remaining allowance differs from the request. Check /wallet",
            ));
        }
        Ok(())
    }
}
