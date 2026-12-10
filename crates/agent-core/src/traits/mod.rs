//! 跨模块契约 trait。
//!
//! 这里是「契约优先」的核心：所有模块只依赖这些 trait，不依赖彼此的具体实现，
//! 因此可以并行开发、独立测试、任意替换实现。

pub mod context;
pub mod llm;
pub mod memory;
pub mod permission;
pub mod tool;

pub use context::{
    AssembledContext, ContextAssembler, ContextBudget, ContextCompactor, ContextInput, DocumentRef,
    DroppedItem, Snippet,
};
pub use llm::{
    ChatRequest, ChatResponse, ChatStreamEvent, LlmClient, LlmStream, RequestMetadata,
    ToolCallDelta, ToolChoice,
};
pub use memory::{
    ConservativeWritePolicy, MemoryHit, MemoryKind, MemoryQuery, MemoryRecord, MemoryScope,
    MemorySource, MemoryStatus, MemoryStore, MemoryWriteCandidate, MemoryWriteDecision,
    MemoryWritePolicy, Provenance,
};
pub use permission::{
    ApprovalChannel, ApprovalOutcome, ApprovalRequest, DecisionSource, PermissionDecision,
    PermissionEngine, PermissionOutcome, PermissionRequest,
};
pub use tool::{
    Artifact, RiskLevel, SideEffect, Tool, ToolContext, ToolInvocation, ToolOutput, ToolRegistry,
    ToolSource, ToolSpec,
};
