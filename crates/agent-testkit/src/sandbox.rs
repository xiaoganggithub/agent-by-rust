//! 工具沙箱 fixture：临时工作区 + 样例文件 + 路径边界断言。
//!
//! 目标：工具测试既不污染仓库，又能断言「不得越出工作区」（PERM/TOOL 的核心安全属性）。
//! 路径校验先做词法归一（`..`/`.`），再对已存在的路径做真实 canonicalize 复核（防符号链接逃逸）。

use std::path::{Component, Path, PathBuf};

use agent_core::error::{AgentError, Result};

/// 沙箱：临时工作区。
#[derive(Debug)]
pub struct Sandbox {
    root: tempfile::TempDir,
}

impl Sandbox {
    /// 空工作区。
    pub fn new() -> Result<Self> {
        let root = tempfile::tempdir()
            .map_err(|e| AgentError::internal(format!("无法创建沙箱目录：{e}")).with_source(e))?;
        Ok(Self { root })
    }

    /// 带样例文件的工作区。键为相对路径，值为文件内容。
    pub fn with_files<I, P, C>(files: I) -> Result<Self>
    where
        I: IntoIterator<Item = (P, C)>,
        P: AsRef<Path>,
        C: AsRef<[u8]>,
    {
        let sandbox = Self::new()?;
        for (rel, content) in files {
            sandbox.write(rel, content)?;
        }
        Ok(sandbox)
    }

    /// 工作区根目录（绝对路径）。
    pub fn root(&self) -> &Path {
        self.root.path()
    }

    /// 词法归一后的根目录（用于比较）。
    pub fn normalized_root(&self) -> PathBuf {
        normalize(self.root.path())
    }

    /// 把相对路径拼到工作区并做边界校验。
    pub fn path(&self, rel: impl AsRef<Path>) -> Result<PathBuf> {
        self.resolve(self.root.path().join(rel.as_ref()))
    }

    /// 校验任意路径（绝对或相对）是否落在工作区内，返回归一后的绝对路径。
    pub fn resolve(&self, candidate: impl AsRef<Path>) -> Result<PathBuf> {
        let candidate = candidate.as_ref();
        let absolute = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.root.path().join(candidate)
        };
        let normalized = normalize(&absolute);
        let root = self.normalized_root();
        if !normalized.starts_with(&root) {
            return Err(AgentError::permission_denied(
                "sandbox",
                format!(
                    "路径越出沙箱工作区：{}（根目录 {}）",
                    normalized.display(),
                    root.display()
                ),
            ));
        }
        // 已存在的路径再做一次真实解析，防符号链接逃逸。
        if let Ok(real) = std::fs::canonicalize(&normalized) {
            let root_real = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
            if !real.starts_with(&root_real) {
                return Err(AgentError::permission_denied(
                    "sandbox",
                    format!("路径经符号链接逃出工作区：{}", real.display()),
                ));
            }
        }
        Ok(normalized)
    }

    /// 是否在边界内（不抛错）。
    pub fn is_within(&self, candidate: impl AsRef<Path>) -> bool {
        self.resolve(candidate).is_ok()
    }

    /// 断言在边界内，否则返回权限错误。
    pub fn assert_within(&self, candidate: impl AsRef<Path>) -> Result<()> {
        self.resolve(candidate).map(|_| ())
    }

    /// 写文件（自动创建父目录）。
    pub fn write(&self, rel: impl AsRef<Path>, content: impl AsRef<[u8]>) -> Result<PathBuf> {
        let path = self.path(rel)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                AgentError::internal(format!("无法创建目录 {}：{e}", parent.display()))
                    .with_source(e)
            })?;
        }
        std::fs::write(&path, content).map_err(|e| {
            AgentError::tool("sandbox.write", format!("写文件失败：{e}")).with_source(e)
        })?;
        Ok(path)
    }

    /// 读文件（UTF-8）。
    pub fn read(&self, rel: impl AsRef<Path>) -> Result<String> {
        let path = self.path(rel)?;
        std::fs::read_to_string(&path).map_err(|e| {
            AgentError::tool("sandbox.read", format!("读文件失败：{e}")).with_source(e)
        })
    }

    pub fn exists(&self, rel: impl AsRef<Path>) -> bool {
        self.path(rel).map(|p| p.exists()).unwrap_or(false)
    }

    /// 工作区内的全部文件（相对路径，按字典序）。
    pub fn list(&self) -> Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        collect_files(self.root.path(), self.root.path(), &mut out)?;
        out.sort();
        Ok(out)
    }

    /// 断言文件存在。
    pub fn assert_exists(&self, rel: impl AsRef<Path>) -> Result<()> {
        let rel = rel.as_ref();
        if self.exists(rel) {
            Ok(())
        } else {
            Err(AgentError::tool(
                "sandbox.assert_exists",
                format!("文件不存在：{}", rel.display()),
            ))
        }
    }

    /// 断言文件内容等于期望值。
    pub fn assert_content(&self, rel: impl AsRef<Path>, expected: &str) -> Result<()> {
        let actual = self.read(rel)?;
        if actual == expected {
            Ok(())
        } else {
            Err(AgentError::tool(
                "sandbox.assert_content",
                format!("内容不符：期望 {expected:?}，实际 {actual:?}"),
            ))
        }
    }
}

/// 词法归一：消除 `.` 与 `..`，不访问文件系统。
///
/// 绝对路径在根处遇到 `..` 时按 OS 语义夹紧到根；相对路径则保留 `..`（交给上层判定越界）。
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() && !out.has_root() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let entries = std::fs::read_dir(dir).map_err(|e| {
        AgentError::tool(
            "sandbox.list",
            format!("无法读取目录 {}：{e}", dir.display()),
        )
        .with_source(e)
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            AgentError::tool("sandbox.list", format!("读取目录项失败：{e}")).with_source(e)
        })?;
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, out)?;
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_and_reads_sample_files() {
        let sb =
            Sandbox::with_files([("a.txt", "hello"), ("sub/b.txt", "world")]).expect("sandbox");
        assert_eq!(sb.read("a.txt").expect("read"), "hello");
        assert_eq!(sb.read("sub/b.txt").expect("read"), "world");
        assert!(sb.exists("a.txt"));
        assert!(!sb.exists("missing.txt"));
        assert_eq!(
            sb.list().expect("list"),
            vec![PathBuf::from("a.txt"), PathBuf::from("sub/b.txt")]
        );
    }

    #[test]
    fn escapes_are_rejected() {
        let sb = Sandbox::new().expect("sandbox");
        for bad in ["../outside.txt", "sub/../../outside.txt", "/etc/passwd"] {
            let err = sb.resolve(bad).expect_err("must reject");
            assert_eq!(err.code(), "permission_denied");
            assert!(!sb.is_within(bad));
        }
    }

    #[test]
    fn inner_traversal_staying_inside_is_allowed() {
        let sb = Sandbox::with_files([("sub/a.txt", "x")]).expect("sandbox");
        let p = sb.resolve("sub/../sub/a.txt").expect("allowed");
        assert!(p.ends_with("sub/a.txt"));
        assert!(sb.is_within("./sub/./a.txt"));
    }

    #[test]
    fn symlink_escape_is_rejected() {
        let sb = Sandbox::new().expect("sandbox");
        let outside = tempfile::tempdir().expect("outside");
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "top-secret").expect("write");

        #[cfg(unix)]
        {
            let link = sb.root().join("link");
            std::os::unix::fs::symlink(&secret, &link).expect("symlink");
            let err = sb
                .resolve("link")
                .expect_err("symlink escape must be rejected");
            assert_eq!(err.code(), "permission_denied");
        }
    }

    #[test]
    fn assert_helpers_report_missing_or_wrong_content() {
        let sb = Sandbox::with_files([("a.txt", "hello")]).expect("sandbox");
        sb.assert_exists("a.txt").expect("exists");
        sb.assert_content("a.txt", "hello").expect("content");
        assert!(sb.assert_exists("b.txt").is_err());
        assert!(sb.assert_content("a.txt", "bye").is_err());
    }

    #[test]
    fn normalize_resolves_dot_segments() {
        assert_eq!(normalize(Path::new("/a/./b/../c")), PathBuf::from("/a/c"));
        assert_eq!(normalize(Path::new("/../x")), PathBuf::from("/x"));
    }
}
