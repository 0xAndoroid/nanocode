use nanocode_tempo::{
    Address, TEMPO_TRANSACTION_TYPE, U256,
    abi::{self, Token},
    hex, keccak256,
    rlp::Reader,
};
use serde_json::{Value, json};

use super::{
    ACCOUNT_KEYCHAIN_ADDRESS, CHAIN_ID, CONFIGURABLE, Fault, MACH, MONTH, MONTHLY, WORD, Wallet,
    keys,
};
use crate::session::channel::{OPEN_SIGNATURE, TIP20_CHANNEL_RESERVE_ADDRESS, TOP_UP_SIGNATURE};
use crate::tx::SIGNATURE_TRANSFER_WITH_MEMO;

const VALIDITY: u64 = 300;
const CLOCK_SKEW: u64 = 60;
const DOLLAR: u128 = 1_000_000_000_000_000_000;
const AUTHORIZE: &str = "authorizeKey(address,uint8,(uint64,bool,(address,uint256,uint64)[],bool,(address,(bytes4,address[])[])[]))";
const UPGRADE: &str = "upgradeAccount(uint8,(address,uint8)[])";
const TRANSFERS: &[&str] = &[SIGNATURE_TRANSFER_WITH_MEMO, "transfer(address,uint256)"];
const CHANNELS: &[&str] = &[
    OPEN_SIGNATURE,
    TOP_UP_SIGNATURE,
    "requestClose((address,address,address,address,bytes32,address,bytes32))",
    "withdraw((address,address,address,address,bytes32,address,bytes32))",
];
const SCOPES: [(Address, &[&str]); 2] =
    [(MACH, TRANSFERS), (TIP20_CHANNEL_RESERVE_ADDRESS, CHANNELS)];

fn uint(value: u64) -> Token {
    Token::Uint(U256::from_u64(value))
}

fn rules(signatures: &[&str]) -> Token {
    Token::Array(
        signatures
            .iter()
            .map(|signature| {
                let mut word = [0; WORD];
                word[..abi::SELECTOR].copy_from_slice(&abi::selector(signature));
                Token::Tuple(vec![Token::FixedBytes(word), Token::Array(vec![])])
            })
            .collect(),
    )
}

fn authorize(key: Address, expiry: u64) -> Vec<u8> {
    let limits = vec![Token::Tuple(vec![
        Token::Address(MACH),
        Token::Uint(U256::from_u128(MONTHLY)),
        uint(MONTH),
    ])];
    let scopes = SCOPES
        .map(|(target, signatures)| Token::Tuple(vec![Token::Address(target), rules(signatures)]));
    let config = Token::Tuple(vec![
        uint(expiry),
        Token::Bool(true),
        Token::Array(limits),
        Token::Bool(false),
        Token::Array(scopes.into()),
    ]);
    abi::call(AUTHORIZE, &[Token::Address(key), uint(0), config])
}

fn upgrade(owner: Address) -> Vec<u8> {
    let entry = Token::Tuple(vec![Token::Address(owner), uint(1)]);
    abi::call(UPGRADE, &[uint(1), Token::Array(vec![entry])])
}

fn commitment(account: Address, owner: Address) -> [u8; WORD] {
    let mut salt = b"tempo:configurable-account:upgrade".to_vec();
    salt.extend_from_slice(account.as_bytes());
    let mut bytes = b"tempo:configurable-account:config".to_vec();
    bytes.extend_from_slice(&keccak256(salt));
    bytes.extend_from_slice(&1u64.to_be_bytes());
    bytes.extend_from_slice(&[1, 1]);
    bytes.extend_from_slice(owner.as_bytes());
    bytes.push(1);
    keccak256(bytes)
}

fn call<'a>(calls: &mut Reader<'a>, expected: Address) -> Result<&'a [u8], Fault> {
    let mut entry = calls.list()?;
    if Address(entry.fixed()?) != expected || !entry.bytes()?.is_empty() {
        return Err(Fault::config("unexpected claim target or value"));
    }
    let input = entry.bytes()?;
    entry.finish()?;
    Ok(input)
}

fn fees(tx: &mut Reader<'_>) -> Result<u128, Fault> {
    let amount = |reader: &mut Reader<'_>| -> Result<u128, Fault> {
        U256::from_be_slice(reader.uint(size_of::<u128>())?)?
            .to_u128()
            .ok_or_else(|| Fault::config("invalid claim fee"))
    };
    let priority = amount(tx)?;
    let fee = amount(tx)?;
    let gas = tx.u64()?;
    if priority > fee || gas == 0 {
        return Err(Fault::config("invalid claim gas or priority fee"));
    }
    fee.checked_mul(u128::from(gas))
        .ok_or_else(|| Fault::config("claim fee overflow"))
}

fn validate_terms(tx: &mut Reader<'_>, fee: u128) -> Result<u64, Fault> {
    tx.list()?.finish()?;
    if tx.fixed::<WORD>()? != [0xff; WORD] || tx.u64()? != 0 {
        return Err(Fault::config("claim must use an expiring nonce"));
    }
    let now = keys::unix_now();
    let before = tx.u64()?;
    let after = tx.u64()?;
    if before <= now
        || before > now + VALIDITY + CLOCK_SKEW
        || after > now + CLOCK_SKEW
        || after >= before
    {
        return Err(Fault::config("unexpected claim validity window"));
    }
    let token = tx.bytes()?;
    match tx.bytes()? {
        [0] if token.is_empty() => {}
        [] if fee <= DOLLAR
            && fee > 0
            && (token.is_empty()
                || token.len() == nanocode_tempo::ADDRESS_BYTES
                    && token.starts_with(&[0x20, 0xc0])) => {}
        _ => {
            return Err(Fault::config(
                "unexpected claim fee payer, token or fee over $1",
            ));
        }
    }
    tx.list()?.finish()?;
    tx.finish()?;
    Ok(before)
}

pub(super) struct Verified {
    pub(super) commitment: [u8; WORD],
    pub(super) valid_before: u64,
    pub(super) signature: String,
}

impl Wallet {
    pub(super) fn claim(&self, expiry: u64) -> Result<Value, Fault> {
        let scopes = SCOPES.into_iter().flat_map(|(target, signatures)| {
            signatures.iter().map(move |signature| json!({
                "address": format!("{target:#x}"), "selector": hex::encode_prefixed(abi::selector(signature)),
            }))
        }).collect::<Vec<_>>();
        Ok(json!({
            "chain": CHAIN_ID,
            "account": self.stored.account,
            "config": { "guest_public_key": self.public_key()? },
            "access_key": {
                "address": format!("{:#x}", self.access_key()),
                "expiry": expiry,
                "limits": [{ "token": format!("{MACH:#x}"), "limit": MONTHLY.to_string(), "period": MONTH }],
                "scopes": scopes,
            },
        }))
    }

    pub(super) fn verify(&self, pending: &Value, expiry: u64) -> Result<Verified, Fault> {
        let bytes = hex::decode(super::device::field(pending, "transaction")?)?;
        let digest = hex::decode_array::<WORD>(super::device::field(pending, "digest")?)?;
        if keccak256(&bytes) != digest || expiry <= keys::unix_now() {
            return Err(Fault::config("claim digest mismatch or expired access key"));
        }
        let mut reader = Reader::new(
            bytes
                .strip_prefix(&[TEMPO_TRANSACTION_TYPE])
                .ok_or_else(|| Fault::config("expected an unsigned Tempo transaction"))?,
        );
        let mut tx = reader.list()?;
        reader.finish()?;
        if tx.u64()? != CHAIN_ID {
            return Err(Fault::config("claim is for another chain"));
        }
        let fee = fees(&mut tx)?;
        let mut calls = tx.list()?;
        if call(&mut calls, ACCOUNT_KEYCHAIN_ADDRESS)? != authorize(self.access_key(), expiry) {
            return Err(Fault::config(
                "claim changed the agent key, limits or payment scopes",
            ));
        }
        let input = call(&mut calls, CONFIGURABLE)?;
        calls.finish()?;
        let offset = abi::SELECTOR + 3 * WORD;
        let mut owner = abi::Decoder::new(
            input
                .get(offset..)
                .ok_or_else(|| Fault::config("missing passkey"))?,
        );
        let owner = owner.address()?;
        if owner.is_zero()
            || owner == self.account
            || owner == self.access_key()
            || input != upgrade(owner)
        {
            return Err(Fault::config(
                "claim must transfer ownership to one new passkey",
            ));
        }
        let valid_before = validate_terms(&mut tx, fee)?;
        let signature = self.guest()?.sign_prehash(&digest)?;
        Ok(Verified {
            commitment: commitment(self.account, owner),
            valid_before,
            signature: hex::encode_prefixed([signature.r, signature.s].concat()),
        })
    }
}
