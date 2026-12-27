use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use nanocode_tempo::{Address, SigningKey, U256, abi, hex};
use serde::{Deserialize, Serialize};

use super::{
    accounts,
    error::Fault,
    keys::{self, AccessKey, KeySigner},
    rpc::Rpc,
    tx::{self, ACCOUNT_KEYCHAIN_ADDRESS, CHAIN_ID, MACH},
};

mod claim;
mod device;

pub use device::Approval;

const WALLET: &str = "wallet.json";
const CONFIGURABLE: Address = tx::address("aacc000000000000000000000000000000000000");
pub const UNIT: u128 = 1_000_000;
pub const MONTHLY: u128 = 100 * UNIT;
const DAY: u64 = 24 * 60 * 60;
const MONTH: u64 = 30 * DAY;
const YEAR: u64 = 365 * DAY;
const WORD: usize = 32;

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
enum Owner {
    Guest {
        secret: [u8; WORD],
    },
    Pending {
        secret: [u8; WORD],
        commitment: [u8; WORD],
        valid_before: u64,
        expiry: u64,
    },
    Passkey {
        expiry: u64,
    },
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    account: String,
    agent: [u8; WORD],
    owner: Owner,
}

pub struct Wallet {
    path: PathBuf,
    account: Address,
    agent: KeySigner,
    stored: Stored,
}

pub struct Allowance {
    pub remaining: U256,
    pub resets_at: u64,
}

impl Allowance {
    pub fn days_until_reset(&self) -> u64 {
        self.resets_at
            .saturating_sub(keys::unix_now())
            .div_ceil(DAY)
    }
}

fn random() -> Result<[u8; WORD], Fault> {
    let mut secret = [0; WORD];
    nanocode_platform::fill_random(&mut secret)?;
    Ok(secret)
}

fn private(path: &Path) -> Result<File, Fault> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    Ok(options.open(path)?)
}

fn save(path: &Path, stored: &Stored) -> Result<(), Fault> {
    let temporary = path.with_extension(hex::encode(random()?));
    let mut file = private(&temporary)?;
    let saved = (|| {
        file.write_all(&serde_json::to_vec(stored)?)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        #[cfg(unix)]
        File::open(
            path.parent()
                .ok_or_else(|| Fault::config("wallet needs a directory"))?,
        )?
        .sync_all()?;
        Ok(())
    })();
    if saved.is_err() {
        let _ = fs::remove_file(temporary);
    }
    saved
}

fn lock_file(path: &Path) -> Result<File, Fault> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    Ok(options.open(path.with_extension("lock"))?)
}

fn lock(path: &Path) -> Result<File, Fault> {
    let lock = lock_file(path)?;
    lock.try_lock()
        .map_err(|error| Fault::config(format!("wallet busy: {error}")))?;
    Ok(lock)
}

impl Wallet {
    fn path() -> Result<PathBuf, Fault> {
        Ok(accounts::default_credentials_path()
            .map_err(|error| Fault::config(error.to_string()))?
            .with_file_name(WALLET))
    }

    pub fn open() -> Result<(Self, bool), Fault> {
        Self::open_at(Self::path()?)
    }

    pub fn revision() -> Result<[u8; WORD], Fault> {
        Ok(nanocode_tempo::sha256(fs::read(Self::path()?)?))
    }

    pub fn fingerprint(&self) -> Result<[u8; WORD], Fault> {
        Ok(nanocode_tempo::sha256(serde_json::to_vec(&self.stored)?))
    }

    fn open_at(path: PathBuf) -> Result<(Self, bool), Fault> {
        let directory = path
            .parent()
            .ok_or_else(|| Fault::config("wallet needs a directory"))?;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(directory)?;
        let mut created = false;
        if !path.try_exists()? {
            let guard = lock_file(&path)?;
            guard.lock()?;
            if !path.try_exists()? {
                let secret = random()?;
                let account = SigningKey::p256(&secret)?.address();
                let stored = Stored {
                    account: format!("{account:#x}"),
                    agent: random()?,
                    owner: Owner::Guest { secret },
                };
                SigningKey::secp256k1(&stored.agent)?;
                save(&path, &stored)?;
                created = true;
            }
            drop(guard);
        }
        let stored: Stored = serde_json::from_slice(&fs::read(&path)?)?;
        let account: Address = stored.account.parse()?;
        let agent = KeySigner::secp256k1(&stored.agent)
            .map_err(|error| Fault::config(error.to_string()))?;
        if account.is_zero() || agent.address() == account {
            return Err(Fault::config("invalid wallet keys"));
        }
        let wallet = Self {
            path,
            account,
            agent,
            stored,
        };
        if let Some(key) = wallet.root()?
            && key.address() != account
        {
            return Err(Fault::config("wallet key does not match the saved account"));
        }
        Ok((wallet, created))
    }

    pub const fn account(&self) -> Address {
        self.account
    }

    pub fn access_key(&self) -> Address {
        self.agent.address()
    }

    pub const fn protected(&self) -> bool {
        matches!(self.stored.owner, Owner::Passkey { .. })
    }

    pub const fn pending(&self) -> bool {
        matches!(self.stored.owner, Owner::Pending { .. })
    }

    fn root(&self) -> Result<Option<SigningKey>, Fault> {
        match &self.stored.owner {
            Owner::Guest { secret } | Owner::Pending { secret, .. } => {
                Ok(Some(SigningKey::p256(secret)?))
            }
            Owner::Passkey { .. } => Ok(None),
        }
    }

    pub(crate) fn signer(&self) -> Result<AccessKey, Fault> {
        let key = match self.stored.owner {
            Owner::Guest { secret } => {
                KeySigner::p256(&secret, false).map_err(|error| Fault::config(error.to_string()))?
            }
            Owner::Passkey { expiry } if expiry > keys::unix_now() => self.agent.clone(),
            Owner::Passkey { .. } => {
                return Err(Fault::config(
                    "wallet access key expired. Open /wallet to manage it",
                ));
            }
            Owner::Pending { .. } => {
                return Err(Fault::config(
                    "wallet upgrade pending. Run /wallet 2fa to check it",
                ));
            }
        };
        Ok(AccessKey::wallet(self.account, key))
    }

    pub(crate) fn voucher(&self) -> KeySigner {
        self.agent.clone()
    }

    fn rpc() -> Result<Rpc, Fault> {
        Ok(Rpc::new(None, tx::settlement_rpc_url(CHAIN_ID)?))
    }

    pub async fn balance(&self) -> Result<U256, Fault> {
        tx::balance_of(&Self::rpc()?, MACH, self.account)
            .await
            .map_err(|error| Fault::http(format!("MACH balance: {error}")))
    }

    pub async fn allowance(&self) -> Result<Option<Allowance>, Fault> {
        if !self.protected() {
            return Ok(None);
        }
        let rpc = Self::rpc()?;
        let key = self.access_key();
        let info = tx::get_key(&rpc, self.account, key)
            .await
            .map_err(|error| Fault::http(error.to_string()))?;
        if info.key_id != key
            || info.is_revoked
            || info.expiry <= keys::unix_now()
            || !info.enforce_limits
        {
            return Err(Fault::config(
                "wallet access key missing, revoked, expired or unrestricted",
            ));
        }
        remaining(&rpc, self.account, key).await.map(Some)
    }
}

pub(crate) async fn available(
    rpc: &Rpc,
    account: Address,
    key: Address,
    required: u128,
) -> Result<u128, Fault> {
    let allowance = remaining(rpc, account, key).await?;
    let left = allowance
        .remaining
        .to_u128()
        .ok_or_else(|| Fault::config("invalid MACH allowance"))?;
    if left < required || left == 0 {
        return Err(Fault::SpendingLimitExceeded {
            token: "MACH (base units)".to_owned(),
            limit: left.to_string(),
            required: required.to_string(),
        });
    }
    Ok(left)
}

async fn remaining(rpc: &Rpc, account: Address, key: Address) -> Result<Allowance, Fault> {
    let data = abi::call(
        "getRemainingLimitWithPeriod(address,address,address)",
        &[
            abi::Token::Address(account),
            abi::Token::Address(key),
            abi::Token::Address(MACH),
        ],
    );
    let answer = read(rpc, ACCOUNT_KEYCHAIN_ADDRESS, data).await?;
    let mut decoder = abi::Decoder::new(&answer);
    let remaining = decoder.uint()?;
    let resets_at = decoder
        .uint()?
        .to_u64()
        .ok_or_else(|| Fault::config("invalid allowance reset time"))?;
    decoder.finish()?;
    Ok(Allowance {
        remaining,
        resets_at,
    })
}

async fn read(rpc: &Rpc, to: Address, input: Vec<u8>) -> Result<Vec<u8>, Fault> {
    let call = tx::TempoTransactionRequest {
        to: Some(to),
        input: Some(input),
        ..Default::default()
    };
    tx::eth_call(rpc, &call)
        .await
        .map_err(|error| Fault::http(error.to_string()))
}
