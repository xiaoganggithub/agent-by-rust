//! # agent-config
//!
//! 配置管理：分层配置与合并（CFG-01）、校验 fail-fast（CFG-02）、密钥与脱敏（CFG-03）、
//! 运行期动态配置（CFG-04）、配置快照（CFG-05）。
//!
//! 契约来源：`agent_core`（[`agent_core::Redactor`]、错误模型、能力矩阵、价目表）。
//!
//! **provider 事实必须集中在此**（模型名与别名、base_url、价目与生效日期、并发上限、
//! 能力矩阵），禁止散落硬编码。见 [`providers`]。
//!
//! ## 快速上手
//!
//! ```no_run
//! use agent_config::{LoadOptions, load};
//!
//! let effective = load(LoadOptions::new().file("/etc/agent/config.toml"))?;
//! println!("{}", effective.effective_toml()?);   // 导出「生效配置」
//! println!("{}", effective.explain());           // 每个值来自哪一层
//! # Ok::<(), agent_core::AgentError>(())
//! ```
//!
//! ## 分层优先级
//!
//! 内置默认 < 配置文件 < 环境变量 < 运行时覆盖（[`layer::Layer`]）。
//! 写错字段名会在**每一层**被 [`spec`] 拦下并指出字段路径（启动失败）。
//!
//! ## 价目占位值警告
//!
//! 内置单价是**占位值**（由成本量级估算反推），不可用于生产账本。
//! 见 [`providers::PRICE_PLACEHOLDER_NOTICE`]。

pub mod error;
pub mod layer;
pub mod load;
pub mod pricing;
pub mod providers;
pub mod redact;
pub mod schema;
pub mod secrets;
pub mod snapshot;
pub mod spec;
pub mod store;
pub mod validate;

pub use agent_core;

pub use error::{ConfigIssue, Severity, codes, issues_to_error};
pub use layer::{Layer, SourceInfo};
pub use load::{
    DEFAULT_ENV_PREFIX, EffectiveConfig, LoadOptions, Overrides, default_config_path, load,
    load_default_file, load_from_str,
};
pub use pricing::{price_table, price_table_for_config, price_table_for_provider};
pub use providers::{ModelFacts, ProviderFacts, ResolvedModel};
pub use redact::{PatternRedactor, REDACTED, RedactingSink, is_sensitive_key};
pub use schema::{
    CONFIG_SCHEMA_VERSION, Config, PermissionMode, PermissionRule, PriceOverride, RedactionMode,
    SecretRef, TokenPriceSpec,
};
pub use secrets::{
    CommandSecretSource, EnvSecretSource, KeyringBackend, KeyringSecretSource, SecretResolver,
    SecretSource, secret_string,
};
pub use snapshot::{TurnConfigSnapshot, canonical_json, hash_str, stable_hash};
pub use spec::{Field, Kind, Node};
pub use store::{CONFIG_CHANGED_EVENT, ConfigChange, ConfigStore, ConfigVersion};
pub use validate::{collect_issues, validate};
