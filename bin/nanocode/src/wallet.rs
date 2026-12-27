use nanocode_mpp::{
    error::Fault,
    wallet::{Approval, UNIT, Wallet},
};
use nanocode_sync::mpsc::UnboundedSender;
use nanocode_tui::transcript::NoticeLevel;

use crate::{
    app::{App, AppEvent},
    login::browse,
};

const HELP: &str = "/wallet · /wallet fund [5–100] · /wallet 2fa · /wallet limit [usd]";
const FUND: &str = "Use /wallet fund to buy MACH by card, then choose a tempo/ model with /model.";
const BACKUP: &str =
    "Only this machine holds the owner key. Use /wallet 2fa to move ownership to a passkey.";
const LIMIT: &str = "Use /wallet limit 150 to set $150 available now and every 30 days. The passkey must approve the change.";

type Notices = UnboundedSender<AppEvent>;

enum Command {
    Welcome,
    Show,
    Fund(Option<String>),
    Protect,
    Limit(u128),
}

fn cents(text: &str) -> Option<u128> {
    let text = text.strip_prefix('$').unwrap_or(text);
    let (whole, fraction) = text.split_once('.').unwrap_or((text, "0"));
    if whole.is_empty()
        || fraction.is_empty()
        || fraction.len() > 2
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let base = whole.parse::<u128>().ok()?.checked_mul(100)?;
    let part = fraction.parse::<u128>().ok()? * if fraction.len() == 1 { 10 } else { 1 };
    base.checked_add(part).filter(|amount| *amount > 0)
}

fn parse(argument: &str) -> Option<Command> {
    let parts: Vec<_> = argument.split_whitespace().collect();
    match parts.as_slice() {
        [] | ["limit"] => Some(Command::Show),
        ["fund"] => Some(Command::Fund(None)),
        ["fund", amount] => {
            let count = cents(amount)?;
            (500..=10_000)
                .contains(&count)
                .then(|| Command::Fund(Some(format!("{}.{:02}", count / 100, count % 100))))
        }
        ["2fa"] => Some(Command::Protect),
        ["limit", amount] => Some(Command::Limit(cents(amount)?.checked_mul(UNIT / 100)?)),
        _ => None,
    }
}

impl App {
    pub(crate) fn wallet(&mut self, argument: &str) {
        if let Some(command) = parse(argument) {
            start(self.tx.clone(), command);
        } else {
            self.notice(NoticeLevel::Info, HELP);
        }
    }

    pub(crate) fn welcome_wallet(&self) {
        if self.host.config.clients.tempo_models().is_some() {
            start(self.tx.clone(), Command::Welcome);
        }
    }
}

fn start(tx: Notices, command: Command) {
    nanocode_platform::spawn_task(async move {
        if let Err(error) = run(&tx, command).await {
            drop(tx.send(AppEvent::Notice(
                NoticeLevel::Error,
                format!("Wallet error: {error}"),
            )));
        }
    });
}

fn notice(tx: &Notices, message: String) {
    drop(tx.send(AppEvent::Notice(NoticeLevel::Info, message)));
}

fn approve(tx: &Notices, title: &str, code: &Approval) {
    notice(
        tx,
        format!(
            "{}\nCheck code {} before approving.",
            browse(title, &code.verification_uri_complete),
            code.user_code
        ),
    );
}

async fn run(tx: &Notices, command: Command) -> Result<(), Fault> {
    let (mut wallet, created) = nanocode_platform::spawn_blocking(Wallet::open)
        .await
        .map_err(|error| Fault::Io(error.to_string()))??;
    let account = wallet.account();
    match command {
        Command::Welcome if created => {
            notice(tx, format!("New Tempo wallet {account}\n{FUND}\n{BACKUP}"))
        }
        Command::Welcome if wallet.pending() => notice(
            tx,
            "Wallet upgrade pending. Run /wallet 2fa to check its status.".to_owned(),
        ),
        Command::Welcome => {}
        Command::Show => show(tx, &wallet).await?,
        Command::Fund(amount) => {
            let url = wallet.funding(amount.as_deref()).await?;
            notice(
                tx,
                format!(
                    "{}\nCheck the recipient is {account}. Use /wallet to check the balance.",
                    browse("Buy MACH", &url)
                ),
            );
        }
        Command::Protect if wallet.protected() => show(tx, &wallet).await?,
        Command::Protect => {
            notice(
                tx,
                format!(
                    "Move {account} to a passkey and retire the local owner key. Nanocode will have $100 of MACH every 30 days for one year."
                ),
            );
            wallet
                .protect(|code| approve(tx, "Tempo ID passkey setup", code))
                .await?;
            notice(
                tx,
                format!(
                    "Passkey now owns {account}. The local owner key has been retired.\n{LIMIT}"
                ),
            );
        }
        Command::Limit(_) if !wallet.protected() => {
            return Err(Fault::Config(
                "Run /wallet 2fa to set up a passkey first.".into(),
            ));
        }
        Command::Limit(amount) => {
            let key = wallet.access_key();
            notice(
                tx,
                format!(
                    "Set ${} available now and each 30-day period for {key} on {account}. This resets the remaining allowance.",
                    crate::tempo::mach(amount)
                ),
            );
            wallet
                .update_limit(amount, |code| {
                    approve(tx, "Tempo Wallet limit approval", code)
                })
                .await?;
            show(tx, &wallet).await?;
        }
    }
    Ok(())
}

async fn show(tx: &Notices, wallet: &Wallet) -> Result<(), Fault> {
    let account = wallet.account();
    if wallet.pending() {
        notice(
            tx,
            format!("Tempo wallet {account}\nUpgrade pending. Run /wallet 2fa to check ownership."),
        );
        return Ok(());
    }
    let owner = if wallet.protected() {
        format!("Passkey owner · agent key {}", wallet.access_key())
    } else {
        format!("Local owner · no spending cap\n{BACKUP}")
    };
    notice(tx, format!("Tempo wallet {account}\n{owner}"));
    let (balance, allowance) = nanocode_sync::join!(wallet.balance(), wallet.allowance());
    let amount = balance?
        .to_u128()
        .ok_or_else(|| Fault::Config("MACH balance exceeds display range".into()))?;
    let mut details = format!(
        "{} MACH · /wallet fund to add funds",
        crate::tempo::mach(amount)
    );
    if let Some(allowance) = allowance? {
        let remaining = allowance
            .remaining
            .to_u128()
            .ok_or_else(|| Fault::Config("MACH allowance exceeds display range".into()))?;
        let days = allowance.days_until_reset();
        let unit = if days == 1 { "day" } else { "days" };
        details.push_str(&format!(
            "\n${} left · resets within {days} {unit}. {LIMIT}",
            crate::tempo::mach(remaining)
        ));
    }
    notice(tx, details);
    Ok(())
}
