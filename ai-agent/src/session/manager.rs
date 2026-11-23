use crate::session::model::Session;
use std::{collections::HashMap, sync::RwLock};

#[async_trait::async_trait]
pub trait SessoinManager: Send + Sync
// GAIA 测试需要用到 Send + Sync ，在当前场景下无实际意义，只是为了通过测试
// &self ，被设计为使用内部可变性
{
    async fn create(&self, session_id: &str, user_id: Option<&str>) -> anyhow::Result<Session>;

    async fn get(&self, session_id: &str) -> anyhow::Result<Option<Session>>;

    async fn get_or_create(
        &self,
        session_id: &str,
        user_id: Option<&str>,
    ) -> anyhow::Result<Session>;

    async fn save(&self, session: Session) -> anyhow::Result<()>;
}

pub struct InMemorySessionManager {
    pub sessions: RwLock<HashMap<String, Session>>,
}

impl InMemorySessionManager {
    pub fn new() -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
        }
    }
}

impl Default for InMemorySessionManager {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl SessoinManager for InMemorySessionManager {
    async fn create(&self, session_id: &str, user_id: Option<&str>) -> anyhow::Result<Session> {
        let mut guard = self.sessions.write().unwrap();

        use std::collections::hash_map::Entry;
        match guard.entry(session_id.into()) {
            Entry::Occupied(_) => Err(anyhow::anyhow!("Session already exists: {}.", session_id)),
            Entry::Vacant(v) => {
                let session = Session::new(session_id.into(), user_id.map(Into::into));
                v.insert(session.clone());
                Ok(session)
            }
        }
    }

    async fn get(&self, session_id: &str) -> anyhow::Result<Option<Session>> {
        let guard = self.sessions.read().unwrap();
        Ok(guard.get(session_id).cloned())
    }

    async fn get_or_create(
        &self,
        session_id: &str,
        user_id: Option<&str>,
    ) -> anyhow::Result<Session> {
        let mut guard = self.sessions.write().unwrap();
        Ok(guard
            .entry(session_id.into())
            .or_insert_with(|| Session::new(session_id.into(), user_id.map(Into::into)))
            .clone())
    }

    async fn save(&self, session: Session) -> anyhow::Result<()> {
        let mut guard = self.sessions.write().unwrap();
        guard.insert(session.session_id.clone(), session);
        Ok(())
    }
}
