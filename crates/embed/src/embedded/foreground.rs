use super::{Error, ForegroundKind, ForegroundReceipt, Keep, Session, host};
use nanocode::CodeModeHost;
use nanocode_home::foreground::{Foreground, ForegroundAction, Unknown};
use std::{collections::BTreeSet, sync::Arc};

pub(super) enum Settlement {
    Fresh,
    Ordinary,
    Tracking(Owners),
    Started(Owners),
    Sealed(Owners),
}

pub(super) struct Owners {
    local: Arc<Foreground>,
    hand: Option<Hand>,
}

struct Hand {
    host: Arc<dyn CodeModeHost>,
    incarnation: String,
}

impl Settlement {
    pub(super) fn started(&mut self) {
        if matches!(self, Self::Tracking(_))
            && let Self::Tracking(owners) = std::mem::replace(self, Self::Fresh)
        {
            *self = Self::Started(owners);
        }
    }
}

impl Session {
    fn foreground_hand(&self) -> host::Result<Arc<dyn CodeModeHost>> {
        Ok(self.executors().pin_foreground(self.id())?)
    }

    pub(super) async fn prepare_foreground(&mut self, gated: bool) -> host::Result<()> {
        match (&self.settlement, gated) {
            (Settlement::Fresh | Settlement::Ordinary, false) => {
                self.settlement = Settlement::Ordinary
            }
            (Settlement::Fresh, true) => {
                let local = self.context.track_foreground(self.id())?;
                let host = match self.foreground_hand() {
                    _ if !self.host.config.replace => None,
                    Err(_) if self.keep == Keep::Transient => None,
                    host => Some(host?),
                };
                let hand = match host {
                    Some(host) => {
                        let proof = host
                            .foreground(self.id(), ForegroundAction::Open, "")
                            .await?;
                        if !Arc::ptr_eq(&host, &self.foreground_hand()?) {
                            return Err(Unknown.into());
                        }
                        Some(Hand {
                            host,
                            incarnation: proof.incarnation,
                        })
                    }
                    None => None,
                };
                self.settlement = Settlement::Tracking(Owners { local, hand });
            }
            (Settlement::Tracking(owners) | Settlement::Started(owners), true) => {
                if let Some(hand) = &owners.hand {
                    let host = self.foreground_hand()?;
                    if !Arc::ptr_eq(&hand.host, &host) {
                        return Err(Unknown.into());
                    }
                    host.foreground(self.id(), ForegroundAction::Verify, &hand.incarnation)
                        .await?;
                    if !Arc::ptr_eq(&host, &self.foreground_hand()?) {
                        return Err(Unknown.into());
                    }
                }
            }
            _ => return Err(Unknown.into()),
        }
        Ok(())
    }

    pub async fn drain_foreground(&mut self) -> Result<Vec<ForegroundReceipt>, Error> {
        self.drain_owned().await.map_err(Error::Host)
    }

    async fn drain_owned(&mut self) -> host::Result<Vec<ForegroundReceipt>> {
        if !matches!(self.settlement, Settlement::Started(_)) {
            return Err(Unknown.into());
        }
        if let Settlement::Started(owners) =
            std::mem::replace(&mut self.settlement, Settlement::Fresh)
        {
            self.settlement = Settlement::Sealed(owners);
        }
        let Settlement::Sealed(owners) = &self.settlement else {
            return Err(Unknown.into());
        };
        self.agent.requests_settled().await;
        let remote = async {
            let Some(hand) = &owners.hand else {
                return Ok(Vec::new());
            };
            if !Arc::ptr_eq(&hand.host, &self.foreground_hand()?) {
                return Err(Unknown.into());
            }
            let proof = hand
                .host
                .foreground(self.id(), ForegroundAction::Drain, &hand.incarnation)
                .await?;
            if !Arc::ptr_eq(&hand.host, &self.foreground_hand()?) {
                return Err(Unknown.into());
            }
            Ok::<_, host::Error>(proof.receipts)
        }
        .await;
        let mut receipts = owners.local.drain().await?;
        receipts.extend(remote?);
        let mut launches = BTreeSet::new();
        for receipt in &receipts {
            if receipt.session_id != self.id()
                || receipt.launch_id.is_empty()
                || receipt.call_id.is_empty()
                || !launches.insert(&receipt.launch_id)
                || (receipt.kind != ForegroundKind::Nested && receipt.exit_code.is_none())
                || receipt
                    .exit_code
                    .is_some_and(|code| (code == 0) != receipt.success)
            {
                return Err(Unknown.into());
            }
        }
        Ok(receipts)
    }
}
