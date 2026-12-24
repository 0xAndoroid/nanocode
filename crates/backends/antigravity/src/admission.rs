use nanocode_sync::{Atom, Signal};
use std::sync::Arc;

#[derive(Clone)]
enum Entry {
    Admitting { count: usize, ended: Arc<Signal> },
    Installing { ended: Arc<Signal> },
}

impl Default for Entry {
    fn default() -> Self {
        Self::Admitting {
            count: 0,
            ended: Arc::new(Signal::new()),
        }
    }
}

#[derive(Default)]
pub(crate) struct Admissions(Atom<Entry>);

impl Admissions {
    pub(crate) async fn admit(&self) -> Admitting<'_> {
        loop {
            let installing = self.0.update(|entry| match entry {
                Entry::Admitting { count, .. } => {
                    *count += 1;
                    None
                }
                Entry::Installing { ended } => Some(Arc::clone(ended)),
            });
            match installing {
                Some(installing) => installing.wait().await,
                None => return Admitting(self),
            }
        }
    }

    pub(crate) fn install(&self) -> Result<Installing<'_>, Arc<Signal>> {
        self.0.update(|entry| match entry {
            Entry::Admitting { count: 0, .. } => {
                *entry = Entry::Installing {
                    ended: Arc::new(Signal::new()),
                };
                Ok(())
            }
            Entry::Admitting { ended, .. } | Entry::Installing { ended } => Err(Arc::clone(ended)),
        })?;
        Ok(Installing(self))
    }
}

pub(crate) struct Admitting<'a>(&'a Admissions);

impl Drop for Admitting<'_> {
    fn drop(&mut self) {
        let ended = self.0.0.update(|entry| match entry {
            Entry::Admitting { count, .. } if *count > 1 => {
                *count -= 1;
                None
            }
            Entry::Admitting { ended, .. } | Entry::Installing { ended } => {
                let ended = Arc::clone(ended);
                *entry = Entry::default();
                Some(ended)
            }
        });
        if let Some(ended) = ended {
            ended.fire();
        }
    }
}

pub(crate) struct Installing<'a>(&'a Admissions);

impl Drop for Installing<'_> {
    fn drop(&mut self) {
        let ended = self.0.0.update(|entry| match std::mem::take(entry) {
            Entry::Admitting { ended, .. } | Entry::Installing { ended } => ended,
        });
        ended.fire();
    }
}
