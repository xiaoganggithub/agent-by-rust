//! 会话授权（PERM-05）。
//!
//! - 授权按 `会话 + 工具 + 副作用` 作用域生效，会话结束即失效；
//! - **不可逆操作永不授权**（`grant` 直接拒绝）；
//! - 可撤销（单条 / 整个会话 / 全部）。

use std::collections::BTreeMap;
use std::sync::Mutex;

use agent_core::traits::tool::{SideEffect, ToolSpec};
use serde::{Deserialize, Serialize};

/// 授权作用域。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GrantKey {
    pub session: String,
    pub tool: String,
    pub side_effect: SideEffect,
}

impl GrantKey {
    pub fn new(session: impl Into<String>, tool: &ToolSpec) -> Self {
        Self {
            session: session.into(),
            tool: tool.name.clone(),
            side_effect: tool.side_effect,
        }
    }
}

impl PartialOrd for GrantKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GrantKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.session
            .cmp(&other.session)
            .then_with(|| self.tool.cmp(&other.tool))
            .then_with(|| {
                side_effect_rank(self.side_effect).cmp(&side_effect_rank(other.side_effect))
            })
    }
}

fn side_effect_rank(side_effect: SideEffect) -> u8 {
    match side_effect {
        SideEffect::None => 0,
        SideEffect::ReadLocal => 1,
        SideEffect::Network => 2,
        SideEffect::WriteLocal => 3,
        SideEffect::Execute => 4,
        SideEffect::ExternalSend => 5,
        SideEffect::Destructive => 6,
    }
}

/// 一条会话授权。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionGrant {
    pub key: GrantKey,
    pub granted_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_id: Option<String>,
}

/// 会话授权存储。
#[derive(Debug, Default)]
pub struct SessionGrantStore {
    grants: Mutex<BTreeMap<GrantKey, SessionGrant>>,
}

impl SessionGrantStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// 授予授权。**不可逆操作一律拒绝**（返回 `false`）。
    pub fn grant(&self, key: GrantKey, granted_at_ms: i64, approval_id: Option<String>) -> bool {
        if key.side_effect.is_irreversible() {
            tracing::warn!(
                tool = %key.tool,
                session = %key.session,
                "拒绝为不可逆操作建立会话授权"
            );
            return false;
        }
        lock(&self.grants).insert(
            key.clone(),
            SessionGrant {
                key,
                granted_at_ms,
                approval_id,
            },
        );
        true
    }

    pub fn contains(&self, key: &GrantKey) -> bool {
        lock(&self.grants).contains_key(key)
    }

    pub fn get(&self, key: &GrantKey) -> Option<SessionGrant> {
        lock(&self.grants).get(key).cloned()
    }

    /// 撤销单条授权。返回是否命中。
    pub fn revoke(&self, key: &GrantKey) -> bool {
        lock(&self.grants).remove(key).is_some()
    }

    /// 撤销某会话全部授权，返回撤销条数。
    pub fn revoke_session(&self, session: &str) -> usize {
        let mut grants = lock(&self.grants);
        let before = grants.len();
        grants.retain(|k, _| k.session != session);
        before - grants.len()
    }

    /// 清空（会话结束 / 进程退出）。返回清空条数。
    pub fn clear(&self) -> usize {
        let mut grants = lock(&self.grants);
        let before = grants.len();
        grants.clear();
        before
    }

    pub fn len(&self) -> usize {
        lock(&self.grants).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn snapshot(&self) -> Vec<SessionGrant> {
        lock(&self.grants).values().cloned().collect()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{external_send_spec, write_spec};

    #[test]
    fn irreversible_grant_is_rejected() {
        let store = SessionGrantStore::new();
        let tool = external_send_spec("send_message", "");
        let key = GrantKey::new("s1", &tool);
        assert!(!store.grant(key.clone(), 1, None));
        assert!(!store.contains(&key));
    }

    #[test]
    fn grant_is_scoped_and_revocable() {
        let store = SessionGrantStore::new();
        let tool = write_spec("fs_write", "");
        let key = GrantKey::new("s1", &tool);
        assert!(store.grant(key.clone(), 42, Some("ap-1".into())));
        assert!(store.contains(&key));
        assert_eq!(store.get(&key).expect("grant").granted_at_ms, 42);

        let other_session = GrantKey::new("s2", &tool);
        assert!(!store.contains(&other_session), "授权不得跨会话");

        assert!(store.revoke(&key));
        assert!(!store.contains(&key));
        assert!(!store.revoke(&key));
    }

    #[test]
    fn revoke_session_and_clear() {
        let store = SessionGrantStore::new();
        let a = GrantKey::new("s1", &write_spec("fs_write", ""));
        let b = GrantKey::new("s1", &write_spec("fs_edit", ""));
        let c = GrantKey::new("s2", &write_spec("fs_write", ""));
        store.grant(a, 1, None);
        store.grant(b, 1, None);
        store.grant(c, 1, None);
        assert_eq!(store.len(), 3);
        assert_eq!(store.revoke_session("s1"), 2);
        assert_eq!(store.len(), 1);
        assert_eq!(store.clear(), 1);
        assert!(store.is_empty());
    }
}
