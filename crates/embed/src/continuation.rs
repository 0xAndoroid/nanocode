use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode::{
    Agent, ModelSelection,
    backend::CompactionResult,
    gates::{ClaudeFold, Extract, GateCut, GateFacts, History, PiFold, log::Hash},
};
use nanocode_agent_host::gate_sessions;
use nanocode_store_sqlite::ForkWrite;
use serde::{Deserialize, Serialize};

use crate::host::{EmbedHost, Result};

#[derive(Clone, Copy)]
pub struct Home<'a> {
    pub path: &'a Path,
    pub host: &'a EmbedHost,
    pub model: &'a ModelSelection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutAttestation {
    NoCut,
    Pending,
    Attested,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Family {
    Claude,
    Pi,
}

impl Family {
    fn of(model: &ModelSelection) -> Result<Self> {
        let family = model.family();
        if family == nanocode::HarnessFamily::Claude {
            Ok(Self::Claude)
        } else if family.as_str() == nanocode::pi::FAMILY {
            Ok(Self::Pi)
        } else {
            Err(format!("{family} does not support carrying turns into a fork").into())
        }
    }

    fn proof(self, history: &History) -> Result<Vec<Hash>> {
        Ok(match self {
            Self::Claude => history.proof::<ClaudeFold>()?,
            Self::Pi => history.proof::<PiFold>()?,
        })
    }

    fn messages(self, history: &History) -> Result<Vec<Hash>> {
        Ok(match self {
            Self::Claude => history.messages::<ClaudeFold>()?,
            Self::Pi => history.messages::<PiFold>()?,
        })
    }
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
enum Stage {
    Born(GateCut),
    Compacted(GateCut),
    Sealed {
        through: GateCut,
        head: GateCut,
        turns: u64,
    },
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
pub struct Receipt {
    token: String,
    family: Family,
    source: String,
    child: String,
    source_slot: i64,
    child_slot: i64,
    cut: GateCut,
    stage: Stage,
}

pub struct Bound {
    path: PathBuf,
    extract: Arc<dyn Extract>,
    receipt: Receipt,
}

fn facts(home: Home<'_>) -> Result<&GateFacts> {
    Ok(home
        .host
        .config
        .gates
        .as_ref()
        .ok_or("a continuation requires durable sessions")?
        .facts())
}

async fn settled(home: Home<'_>, agent: &Agent) -> Result<History> {
    agent.flush().await?;
    let gates = facts(home)?;
    let id = agent.session_id();
    let log = gates.log(id);
    log.ack().await?;
    let history = gates.settled_history(id, None).await?;
    if history.head()? != log.task().await?.head().await? {
        return Err("the open session moved from its durable head".into());
    }
    Ok(history)
}

pub async fn capture(home: Home<'_>, source: &Agent) -> Result<GateCut> {
    let family = Family::of(home.model)?;
    let history = settled(home, source).await?;
    family.proof(&history)?;
    Ok(history.cut())
}

pub async fn compact(
    home: Home<'_>,
    agent: &Agent,
    instructions: Option<&str>,
) -> Result<(Option<CompactionResult>, Result<CutAttestation>)> {
    let cut = Receipt::before_compact(home, agent).await?;
    if let Some(instructions) = instructions.map(str::trim).filter(|text| !text.is_empty()) {
        agent.append_developer_message(instructions).await?;
    }
    let compacted = agent.compact_with_result().await?;
    let attested = match cut {
        None => Ok(CutAttestation::NoCut),
        Some(_) if compacted.is_none() => Ok(CutAttestation::Pending),
        Some(cut) => cut
            .compacted(home, agent)
            .await
            .map(|()| CutAttestation::Attested),
    };
    Ok((compacted, attested))
}

fn scoped(write: &ForkWrite, extract: Arc<dyn Extract>) -> Arc<GateFacts> {
    let (_, logs) = gate_sessions(write.gates(), extract);
    Arc::clone(logs.facts())
}

async fn read(write: &ForkWrite, child: &str) -> Result<Receipt> {
    let body = write
        .receipt(child)
        .await?
        .ok_or("no fork cut for this session")?;
    let receipt: Receipt = serde_json::from_str(&body)?;
    if write.slot(&receipt.source).await? != receipt.source_slot
        || write.slot(child).await? != receipt.child_slot
    {
        return Err("a fork session changed storage slot".into());
    }
    Ok(receipt)
}

impl Receipt {
    async fn store(&self, write: ForkWrite) -> Result<()> {
        write
            .commit(&self.child, &serde_json::to_string(self)?)
            .await?;
        Ok(())
    }

    pub async fn born(home: Home<'_>, source: &str, child: &str, cut: GateCut) -> Result<String> {
        let family = Family::of(home.model)?;
        let write = ForkWrite::begin(home.path).await?;
        let gates = scoped(&write, facts(home)?.log(source).extract());
        let original = gates.settled_history(source, None).await?;
        let seed = gates.settled_history(child, None).await?;
        if original.cut() != cut || family.proof(&original)? != family.proof(&seed)? {
            return Err("the fork did not capture the settled source exactly".into());
        }
        let receipt = Self {
            token: nanocode_platform::uuid_v4().to_string(),
            family,
            source: source.to_owned(),
            child: child.to_owned(),
            source_slot: write.slot(source).await?,
            child_slot: write.slot(child).await?,
            cut,
            stage: Stage::Born(seed.cut()),
        };
        receipt.store(write).await?;
        Ok(receipt.token)
    }

    async fn before_compact(home: Home<'_>, agent: &Agent) -> Result<Option<Self>> {
        if home.host.config.gates.is_none() {
            return Ok(None);
        }
        let id = agent.session_id();
        let Some(body) = ForkWrite::lookup(home.path, id).await? else {
            return Ok(None);
        };
        let receipt: Self = serde_json::from_str(&body)?;
        if let Stage::Born(seed) = receipt.stage
            && receipt.child == id
            && receipt.family == Family::of(home.model)?
            && settled(home, agent).await?.cut() == seed
        {
            return Ok(Some(receipt));
        }
        Ok(None)
    }

    async fn compacted(mut self, home: Home<'_>, agent: &Agent) -> Result<()> {
        let head = settled(home, agent).await?.cut();
        if !matches!(self.stage, Stage::Born(seed) if head.compacted_from(seed)) {
            return Err("no committed compaction from the fork cut".into());
        }
        let write = ForkWrite::begin(home.path).await?;
        if read(&write, &self.child).await? != self {
            return Err("the fork receipt changed during compaction".into());
        }
        self.stage = Stage::Compacted(head);
        self.store(write).await
    }

    async fn seal(mut self, write: ForkWrite, gates: &GateFacts) -> Result<u64> {
        let source = gates.settled_history(&self.source, Some(self.cut)).await?;
        let target = gates.settled_history(&self.child, None).await?;
        let through = source.cut();
        match self.stage {
            Stage::Sealed {
                through: saved,
                head,
                turns,
            } if saved == through && head == target.cut() => return Ok(turns),
            Stage::Compacted(head) if head == target.cut() => {}
            _ => return Err("the fork is not at its compacted cut or sealed head".into()),
        }
        let (turns, expected) = match self.family {
            Family::Claude => target.carry::<ClaudeFold>(source).await?,
            Family::Pi => target.carry::<PiFold>(source).await?,
        };
        let merged = gates.settled_history(&self.child, None).await?;
        if self.family.messages(&merged)? != expected {
            return Err(
                "the stored continuation differs from the compacted history and suffix".into(),
            );
        }
        self.stage = Stage::Sealed {
            through,
            head: merged.cut(),
            turns,
        };
        self.store(write).await?;
        Ok(turns)
    }
}

impl Bound {
    pub async fn new(home: Home<'_>, child: &str, source: &str, token: &str) -> Result<Self> {
        let family = Family::of(home.model)?;
        let extract = facts(home)?.log(child).extract();
        let body = ForkWrite::lookup(home.path, child)
            .await?
            .ok_or("no fork cut for this session")?;
        let receipt: Receipt = serde_json::from_str(&body)?;
        if receipt.child != child
            || receipt.source != source
            || receipt.family != family
            || receipt.token != token
        {
            return Err("the cut is not bound to this source and fork".into());
        }
        Ok(Self {
            path: home.path.to_owned(),
            extract,
            receipt,
        })
    }

    pub async fn seal(self) -> Result<u64> {
        let write = ForkWrite::begin(&self.path).await?;
        if read(&write, &self.receipt.child).await? != self.receipt {
            return Err("the fork receipt was replaced".into());
        }
        let gates = scoped(&write, self.extract);
        self.receipt.seal(write, &gates).await
    }
}
