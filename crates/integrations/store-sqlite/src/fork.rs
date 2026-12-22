use std::{path::Path, sync::Arc};

use nanocode_durability_core::{Sql, SqlAccess, SqlStatement, StoreError};
use nanocode_gatelog::{GateStore, SqlGates, fork_cut_key};

use crate::{BEGIN_WRITE, COMMIT, Sqlite, home_sqlite};

pub struct ForkWrite {
    db: Arc<Sqlite>,
    store: Arc<SqlGates<Sqlite>>,
}

async fn connect(home: &Path) -> Result<Arc<Sqlite>, StoreError> {
    home_sqlite(home).await.map(Arc::new)
}

fn key(child: &str) -> Result<String, StoreError> {
    String::from_utf8(fork_cut_key(child)).map_err(|error| StoreError::Backend(error.to_string()))
}

async fn receipt(db: &Sqlite, child: &str) -> Result<Option<String>, StoreError> {
    let key = key(child)?;
    let session = nanocode_gatelog::Session::new(child)
        .key()
        .cast_signed()
        .to_string();
    let query = SqlStatement {
        sql: "SELECT body FROM mws_template WHERE digest = CAST(?1 AS BLOB) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?2 AS INTEGER) AND root < 0)",
        params: vec![&key, &session],
    };
    let rows = db.run(SqlAccess::Read, "read fork cut", &[query]).await?;
    Ok(rows.into_iter().flatten().flatten().flatten().next())
}

impl ForkWrite {
    pub async fn lookup(home: &Path, child: &str) -> Result<Option<String>, StoreError> {
        let db = connect(home).await?;
        receipt(&db, child).await
    }

    pub async fn begin(home: &Path) -> Result<Self, StoreError> {
        let db = connect(home).await?;
        let store = Arc::new(SqlGates::sole(Arc::clone(&db)).await?);
        let begin = SqlStatement {
            sql: BEGIN_WRITE,
            params: Vec::new(),
        };
        db.run(SqlAccess::Autocommit, "begin fork write", &[begin])
            .await?;
        Ok(Self { db, store })
    }

    pub fn gates(&self) -> Arc<dyn GateStore + Send + Sync> {
        self.store.clone()
    }

    pub async fn slot(&self, id: &str) -> Result<i64, StoreError> {
        let session = nanocode_gatelog::Session::new(id);
        let key = i64::from_ne_bytes(session.key().to_ne_bytes()).to_string();
        let query = SqlStatement {
            sql: "SELECT slot FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root >= 0",
            params: vec![&key, id],
        };
        let rows = self
            .db
            .run(SqlAccess::Read, "read fork slot", &[query])
            .await?;
        let slot = rows
            .into_iter()
            .flatten()
            .flatten()
            .flatten()
            .next()
            .ok_or_else(|| StoreError::NotCommitted("missing fork session".into()))?;
        slot.parse::<i64>()
            .map_err(|error| StoreError::Backend(error.to_string()))
    }

    pub async fn receipt(&self, child: &str) -> Result<Option<String>, StoreError> {
        receipt(&self.db, child).await
    }

    pub async fn commit(self, child: &str, receipt: &str) -> Result<(), StoreError> {
        let key = key(child)?;
        let save = SqlStatement {
            sql: "INSERT OR REPLACE INTO mws_template(digest, body) \
                  VALUES (CAST(?1 AS BLOB), CAST(?2 AS BLOB))",
            params: vec![&key, receipt],
        };
        let commit = SqlStatement {
            sql: COMMIT,
            params: Vec::new(),
        };
        self.db
            .run(SqlAccess::Autocommit, "commit fork write", &[save, commit])
            .await?;
        self.db.close().await
    }
}
