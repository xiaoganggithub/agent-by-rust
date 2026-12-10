//! 风险分级与影响说明（PERM-03）。
//!
//! 工具自报的风险**不可信**：策略可以通过 `risk_floor` 上调风险等级，
//! 不可逆操作（外发 / 破坏性）至少按 `High` 处理，且强制 Ask。

use agent_core::traits::tool::{RiskLevel, SideEffect, ToolSpec};
use serde::{Deserialize, Serialize};

/// 风险评估结果（审计与审批展示都要用）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskAssessment {
    /// 工具自报的风险（不可信，仅作下限）。
    pub declared: RiskLevel,
    /// 策略生效后的风险等级。
    pub effective: RiskLevel,
    /// 上调风险的规则 ID（`risk_floor`）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub escalated_by: Vec<String>,
    /// 是否不可逆操作（永不 Auto）。
    pub irreversible: bool,
}

impl RiskAssessment {
    /// 高风险或不可逆操作强制 Ask。
    pub fn forces_ask(&self) -> bool {
        self.irreversible || self.effective >= RiskLevel::High
    }

    /// 是否允许「本会话始终允许」（不可逆 / 高风险不给）。
    pub fn allows_session_grant(&self) -> bool {
        !self.forces_ask()
    }
}

/// 不可逆操作的最低风险等级（工具自报 `Low` 也按 `High` 处理）。
pub const IRREVERSIBLE_MIN_RISK: RiskLevel = RiskLevel::High;

/// 影响说明：审批时必须展示（不可逆操作必填）。
pub fn impact_description(tool: &ToolSpec) -> String {
    match tool.side_effect {
        SideEffect::ExternalSend => {
            "将向外部发送消息/通知；发送后无法撤回，收件人立即可见".to_string()
        }
        SideEffect::Destructive => "将执行破坏性操作（删除/覆盖），数据可能无法恢复".to_string(),
        SideEffect::Execute => "将在本机执行命令，可能修改系统状态或产生外部副作用".to_string(),
        SideEffect::WriteLocal => "将修改本地文件或配置，内容会被持久化".to_string(),
        SideEffect::Network => "将访问网络资源（只读抓取/搜索），不产生持久副作用".to_string(),
        SideEffect::ReadLocal => "只读访问本地文件，不产生副作用".to_string(),
        SideEffect::None => "纯计算，无副作用".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{external_send_spec, read_only_spec, write_spec};

    #[test]
    fn forces_ask_for_high_risk_and_irreversible() {
        let a = RiskAssessment {
            declared: RiskLevel::Low,
            effective: RiskLevel::Low,
            escalated_by: vec![],
            irreversible: false,
        };
        assert!(!a.forces_ask());
        assert!(a.allows_session_grant());

        let b = RiskAssessment {
            effective: RiskLevel::High,
            ..a.clone()
        };
        assert!(b.forces_ask());
        assert!(!b.allows_session_grant());

        let c = RiskAssessment {
            irreversible: true,
            ..a
        };
        assert!(c.forces_ask());
    }

    #[test]
    fn impact_text_mentions_irreversibility() {
        assert!(impact_description(&external_send_spec("send", "")).contains("无法撤回"));
        assert!(impact_description(&write_spec("w", "")).contains("修改"));
        assert!(impact_description(&read_only_spec("r", "")).contains("只读"));
    }
}
