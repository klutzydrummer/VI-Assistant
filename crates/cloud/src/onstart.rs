//! The worker's boot script, `jobs/worker-onstart.sh`, with the limits filled in.

use crate::Config;

const TEMPLATE: &str = include_str!("../../../jobs/worker-onstart.sh");

/// Vast's onstart field holds at most this many characters
/// (docs.vast.ai/api-reference/creating-instances-with-api).
const VAST_ONSTART_MAX_CHARS: usize = 4048;

/// The rendered script must stay this far under the limit, so a small fix does
/// not need a size hunt. The placeholders only ever shrink when filled.
const ONSTART_BUDGET_CHARS: usize = 3500;

// Fails the build, not a rental, when the template outgrows the budget.
const _: () = assert!(TEMPLATE.len() < ONSTART_BUDGET_CHARS);
const _: () = assert!(ONSTART_BUDGET_CHARS < VAST_ONSTART_MAX_CHARS);

/// A short fingerprint (FNV-1a 64, 16 hex digits) of the embedded, unrendered
/// template. `vi cloud onstart-hash` prints it so paid-run can tell a `vi` built
/// before a watchdog fix from the repo's `jobs/worker-onstart.sh`.
pub fn template_hash() -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in TEMPLATE.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

pub fn render(cfg: &Config) -> String {
    TEMPLATE
        .replace("@IDLE_MINUTES@", &cfg.idle_minutes.to_string())
        .replace("@MAX_MINUTES@", &cfg.max_minutes().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendered_watchdog_counts_alive_files_and_stage_pid_as_live() {
        // Regression: a watchdog without these idle-released a rental mid-push.
        let script = render(&Config::default());
        assert!(script.contains("*.alive"), "{script}");
        assert!(script.contains("stage.pid"), "{script}");
    }

    #[test]
    fn template_hash_is_stable_hex() {
        let h = template_hash();
        assert_eq!(h.len(), 16);
        assert!(h.bytes().all(|b| b.is_ascii_hexdigit()), "{h}");
        assert_eq!(h, template_hash());
    }

    #[test]
    fn fills_every_placeholder() {
        let cfg = Config {
            idle_minutes: 7,
            max_hours: 1.5,
            ..Config::default()
        };
        let script = render(&cfg);
        assert!(!script.contains("_MINUTES@"), "{script}");
        assert!(script.contains("IDLE=$((7 * 60)) MAX=$((90 * 60))"));
        // It travels in an API field; keep it small.
        assert!(
            script.len() < ONSTART_BUDGET_CHARS,
            "{} bytes",
            script.len()
        );
    }

    #[test]
    fn onstart_never_deletes_job_dirs_and_persists_boot() {
        let script = render(&Config::default());
        assert!(!script.contains("rm -rf /root/vi-jobs"), "{script}");
        // The first boot time survives container restarts, so max_hours does
        // not restart from zero.
        assert!(script.contains("export R=/root/vi-jobs"), "{script}");
        assert!(
            script.contains("[ -s $R/.boot ] || date +%s >$R/.boot"),
            "{script}"
        );
        assert!(script.contains("BOOT=$(cat $R/.boot)"), "{script}");
        // A watchdog restarted over ssh has neither R nor Vast's CONTAINER_*
        // vars (ssh sessions do not see the container env), so the boot
        // script saves them and the watchdog falls back to both.
        assert!(
            script.contains("export -p|grep ' CONTAINER_'>/root/.vi-env"),
            "{script}"
        );
        assert!(
            script.contains("R=${R:-/root/vi-jobs};. /root/.vi-env"),
            "{script}"
        );
        // The LIVE logic stays well under Vast's 4048-character onstart field.
        assert!(
            script.len() < ONSTART_BUDGET_CHARS,
            "{} bytes",
            script.len()
        );
    }

    #[test]
    fn onstart_fits_vast_field_with_headroom() {
        // The largest limits make the longest numbers; the script is ASCII, so
        // bytes equal characters.
        let cfg = Config {
            idle_minutes: 99_999,
            max_hours: 9_999.0,
            ..Config::default()
        };
        let script = render(&cfg);
        assert!(script.is_ascii());
        let n = script.chars().count();
        assert!(
            n + 500 < VAST_ONSTART_MAX_CHARS,
            "{n} chars leaves under 500 of {VAST_ONSTART_MAX_CHARS}"
        );
        println!("rendered onstart: {n} chars");
    }

    #[test]
    fn watchdog_has_hard_cap_stop_fallback_and_hold_cap() {
        let script = render(&Config::default());
        // L3 hard self-destroy at the cap + 10 min, whatever else is going on.
        assert!(
            script.contains("-ge $((MAX+600)) ]&&release hard"),
            "{script}"
        );
        // D4: the stop fallback after DELETE is refused.
        assert!(script.contains("DELETE refused; fallback stop"), "{script}");
        assert!(
            script.contains("vastai stop instance $CONTAINER_ID"),
            "{script}"
        );
        // The pending hold is capped at 90 minutes.
        assert!(script.contains("[ $PH -gt 5400 ]&&PH=5400"), "{script}");
    }

    #[test]
    fn onstart_installs_util_linux_tools() {
        // worker-job.sh detaches with setsid and serialises jobs with flock;
        // both come from util-linux, which the runtime image may not carry.
        let script = render(&Config::default());
        assert!(script.contains("setsid flock"), "{script}");
        assert!(script.contains("util-linux"), "{script}");
    }

    #[test]
    fn onstart_prints_hostkeys_and_no_ssh_port() {
        let script = render(&Config::default());
        assert!(script.contains("VI-HOSTKEY"), "{script}");
        assert!(script.contains("/etc/ssh/ssh_host_*_key.pub"), "{script}");
        // Stdout and the log both get it, so a restart can be checked against
        // the host key home recorded.
        assert!(
            script.contains("tee -a /var/log/vi-hostkey.log"),
            "{script}"
        );
        // The external port comes from the authenticated instance API at home;
        // the boot output must not print a port.
        assert!(!script.contains("VI-SSHPORT"), "{script}");
        assert!(
            !script
                .lines()
                .any(|l| l.trim_start().starts_with("echo") && l.to_lowercase().contains("port")),
            "{script}"
        );
    }
}
