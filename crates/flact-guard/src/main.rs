use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SIGINT: i32 = 2;
const SIGKILL: i32 = 9;
const SIGTERM: i32 = 15;
const SIGCONT: i32 = 18;
const SIGSTOP: i32 = 19;

static RUNNING: AtomicBool = AtomicBool::new(true);

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn getuid() -> u32;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

extern "C" fn handle_shutdown_signal(_sig: i32) {
    RUNNING.store(false, Ordering::SeqCst);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuardState {
    Ok,
    Warn,
    Throttled,
    Killed,
}

impl GuardState {
    fn as_str(self) -> &'static str {
        match self {
            GuardState::Ok => "ok",
            GuardState::Warn => "warn",
            GuardState::Throttled => "throttled",
            GuardState::Killed => "killed",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Thresholds {
    cpu_warn: f32,
    cpu_throttle: f32,
    cpu_kill: f32,
    cpu_hysteresis: f32,
    gpu_warn: f32,
    gpu_throttle: f32,
    gpu_kill: f32,
    gpu_hysteresis: f32,
    nvme_warn: f32,
    nvme_throttle: f32,
    nvme_kill: f32,
    nvme_hysteresis: f32,
}

impl Thresholds {
    fn from_env() -> Self {
        let cpu_warn = env_f32("FLACT_CPU_WARN", 83.0);
        let cpu_throttle = env_f32("FLACT_CPU_THROTTLE", 88.0);
        let cpu_kill = env_f32("FLACT_CPU_KILL", 94.0);
        let gpu_warn = env_f32("FLACT_GPU_WARN", 76.0);
        let gpu_throttle = env_f32("FLACT_GPU_THROTTLE", 80.0);
        let gpu_kill = env_f32("FLACT_GPU_KILL", 85.0);
        let nvme_warn = env_f32("FLACT_NVME_WARN", 70.0);
        let nvme_throttle = env_f32("FLACT_NVME_THROTTLE", 74.0);
        let nvme_kill = env_f32("FLACT_NVME_KILL", 78.0);
        Self {
            cpu_warn,
            cpu_throttle,
            cpu_kill,
            cpu_hysteresis: env_f32("FLACT_CPU_HYSTERESIS", 78.0),
            gpu_warn,
            gpu_throttle,
            gpu_kill,
            gpu_hysteresis: env_f32("FLACT_GPU_HYSTERESIS", 72.0),
            nvme_warn,
            nvme_throttle,
            nvme_kill,
            nvme_hysteresis: env_f32("FLACT_NVME_HYSTERESIS", 65.0),
        }
    }
}

fn env_f32(key: &str, default: f32) -> f32 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default)
}

#[derive(Default)]
struct SensorPaths {
    cpu_inputs: Vec<PathBuf>,
    cpu_is_package: bool,
    thermal_zone_fallback: Option<PathBuf>,
    nvme_input: Option<PathBuf>,
}

impl SensorPaths {
    fn discover() -> Self {
        let mut paths = Self::default();

        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let hwmon = entry.path();
                let name = fs::read_to_string(hwmon.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_string();

                if name == "coretemp" {
                    let mut pkg_path = None;
                    let mut all_inputs = Vec::new();
                    if let Ok(files) = fs::read_dir(&hwmon) {
                        for f in files.flatten() {
                            let fname = f.file_name().to_string_lossy().to_string();
                            if fname.starts_with("temp") && fname.ends_with("_input") {
                                let input_path = f.path();
                                let label_name = fname.replace("_input", "_label");
                                let label = fs::read_to_string(hwmon.join(label_name))
                                    .unwrap_or_default()
                                    .trim()
                                    .to_string();
                                if label == "Package id 0" {
                                    pkg_path = Some(input_path.clone());
                                }
                                all_inputs.push(input_path);
                            }
                        }
                    }
                    if let Some(p) = pkg_path {
                        paths.cpu_inputs = vec![p];
                        paths.cpu_is_package = true;
                    } else if !all_inputs.is_empty() {
                        paths.cpu_inputs = all_inputs;
                    }
                } else if name == "nvme" && paths.nvme_input.is_none() {
                    let candidate = hwmon.join("temp1_input");
                    if candidate.exists() {
                        paths.nvme_input = Some(candidate);
                    }
                }
            }
        }

        if let Ok(zones) = fs::read_dir("/sys/class/thermal") {
            for entry in zones.flatten() {
                let zp = entry.path();
                let zname = entry.file_name().to_string_lossy().to_string();
                if !zname.starts_with("thermal_zone") {
                    continue;
                }
                let ztype = fs::read_to_string(zp.join("type"))
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if ztype == "x86_pkg_temp" {
                    let temp_p = zp.join("temp");
                    if temp_p.exists() {
                        paths.thermal_zone_fallback = Some(temp_p);
                        break;
                    }
                }
            }
        }

        paths
    }
}

fn read_millideg(path: &Path) -> Option<f32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .map(|v| v / 1000.0)
}

fn read_cpu_temp(sensors: &SensorPaths) -> Option<f32> {
    let mut max_temp: Option<f32> = None;
    for p in &sensors.cpu_inputs {
        if let Some(t) = read_millideg(p) {
            max_temp = Some(match max_temp {
                Some(cur) => cur.max(t),
                None => t,
            });
        }
    }
    if max_temp.is_some() {
        return max_temp;
    }
    sensors
        .thermal_zone_fallback
        .as_deref()
        .and_then(read_millideg)
}

fn read_nvme_temp(sensors: &SensorPaths) -> Option<f32> {
    sensors.nvme_input.as_deref().and_then(read_millideg)
}

fn read_gpu_metrics() -> (Option<f32>, Option<f32>) {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(out) = output else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(first_line) = text.lines().next() else {
        return (None, None);
    };
    let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 2 {
        return (None, None);
    }
    let temp = parts[0].parse::<f32>().ok();
    let power = parts[1].parse::<f32>().ok();
    (temp, power)
}

fn proc_uid(proc_dir: &Path) -> Option<u32> {
    let status = fs::read_to_string(proc_dir.join("status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            return rest.split_whitespace().next()?.parse::<u32>().ok();
        }
    }
    None
}

fn discover_target_pids(own_pid: i32, my_uid: u32) -> Vec<i32> {
    let mut pids = HashSet::new();

    let pid_file = std::env::var("FLACT_GUARD_PIDFILE")
        .unwrap_or_else(|_| "/tmp/flact-guard.pids".to_string());
    if let Ok(content) = fs::read_to_string(&pid_file) {
        for line in content.lines() {
            if let Ok(pid) = line.trim().parse::<i32>() {
                if pid > 1 && pid != own_pid && Path::new(&format!("/proc/{pid}")).exists() {
                    if proc_uid(Path::new(&format!("/proc/{pid}"))) == Some(my_uid) {
                        pids.insert(pid);
                    }
                }
            }
        }
    }

    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let fname = entry.file_name().to_string_lossy().to_string();
            let Ok(pid) = fname.parse::<i32>() else {
                continue;
            };
            if pid <= 1 || pid == own_pid {
                continue;
            }
            let pdir = entry.path();
            if proc_uid(&pdir) != Some(my_uid) {
                continue;
            }
            let comm = fs::read_to_string(pdir.join("comm"))
                .unwrap_or_default()
                .trim()
                .to_string();
            if comm == "flact-guard" {
                continue;
            }
            let mut matched = comm.starts_with("flact-") || comm.starts_with("flact_");
            if !matched {
                if let Ok(raw) = fs::read(pdir.join("cmdline")) {
                    let arg0 = raw
                        .split(|&b| b == 0)
                        .next()
                        .map(|s| String::from_utf8_lossy(s).to_string())
                        .unwrap_or_default();
                    let base = Path::new(&arg0)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("");
                    if (base.starts_with("flact-") || base.starts_with("flact_"))
                        && base != "flact-guard"
                    {
                        matched = true;
                    }
                }
            }
            if matched {
                pids.insert(pid);
            }
        }
    }

    let mut sorted: Vec<i32> = pids.into_iter().collect();
    sorted.sort_unstable();
    sorted
}

fn send_signal(pid: i32, sig: i32) -> bool {
    if pid <= 1 {
        return false;
    }
    unsafe { kill(pid, sig) == 0 }
}

fn state_dir() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("flact-guard");
        }
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".local/state/flact-guard")
}

fn fmt_opt(v: Option<f32>) -> String {
    match v {
        Some(x) => format!("{x:.1}"),
        None => "null".to_string(),
    }
}

fn write_status_json(
    dir: &Path,
    ts_unix: u64,
    cpu_c: Option<f32>,
    gpu_c: Option<f32>,
    gpu_w: Option<f32>,
    nvme_c: Option<f32>,
    state: GuardState,
    throttled_pids: &[i32],
    tracked_pids: &[i32],
    t: Thresholds,
) {
    let throttled_str: Vec<String> = throttled_pids.iter().map(|p| p.to_string()).collect();
    let tracked_str: Vec<String> = tracked_pids.iter().map(|p| p.to_string()).collect();
    let json = format!(
        concat!(
            "{{\n",
            "  \"timestamp\": {},\n",
            "  \"cpu_c\": {},\n",
            "  \"gpu_c\": {},\n",
            "  \"gpu_w\": {},\n",
            "  \"nvme_c\": {},\n",
            "  \"state\": \"{}\",\n",
            "  \"throttled_pids\": [{}],\n",
            "  \"tracked_pids\": [{}],\n",
            "  \"thresholds\": {{\n",
            "    \"cpu\": {{\"warn\": {:.1}, \"throttle\": {:.1}, \"kill\": {:.1}, \"hysteresis\": {:.1}}},\n",
            "    \"gpu\": {{\"warn\": {:.1}, \"throttle\": {:.1}, \"kill\": {:.1}, \"hysteresis\": {:.1}}},\n",
            "    \"nvme\": {{\"warn\": {:.1}, \"throttle\": {:.1}, \"kill\": {:.1}, \"hysteresis\": {:.1}}}\n",
            "  }}\n",
            "}}\n"
        ),
        ts_unix,
        fmt_opt(cpu_c),
        fmt_opt(gpu_c),
        fmt_opt(gpu_w),
        fmt_opt(nvme_c),
        state.as_str(),
        throttled_str.join(", "),
        tracked_str.join(", "),
        t.cpu_warn,
        t.cpu_throttle,
        t.cpu_kill,
        t.cpu_hysteresis,
        t.gpu_warn,
        t.gpu_throttle,
        t.gpu_kill,
        t.gpu_hysteresis,
        t.nvme_warn,
        t.nvme_throttle,
        t.nvme_kill,
        t.nvme_hysteresis,
    );

    let tmp_path = dir.join("status.json.tmp");
    let final_path = dir.join("status.json");
    if let Ok(mut f) = fs::File::create(&tmp_path) {
        if f.write_all(json.as_bytes()).is_ok() {
            let _ = fs::rename(&tmp_path, &final_path);
        }
    }
}

fn resume_all(throttled: &mut HashSet<i32>) {
    let pids: Vec<i32> = throttled.iter().copied().collect();
    for pid in pids {
        if send_signal(pid, SIGCONT) {
            eprintln!("[flact-guard] SIGCONT pid={pid}");
        }
        throttled.remove(&pid);
    }
}

fn main() {
    unsafe {
        signal(SIGINT, handle_shutdown_signal);
        signal(SIGTERM, handle_shutdown_signal);
    }

    let own_pid = std::process::id() as i32;
    let my_uid = unsafe { getuid() };
    let thresholds = Thresholds::from_env();
    let out_dir = state_dir();
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("[flact-guard] failed to create state dir {:?}: {e}", out_dir);
    }

    let mut sensors = SensorPaths::discover();
    let mut state = GuardState::Ok;
    let mut throttled_pids: HashSet<i32> = HashSet::new();
    let mut tick: u64 = 0;

    eprintln!(
        "[flact-guard] started pid={own_pid} cpu_inputs={} nvme={} gpu_query=nvidia-smi",
        sensors.cpu_inputs.len(),
        sensors.nvme_input.is_some()
    );

    while RUNNING.load(Ordering::SeqCst) {
        let mut cpu_c = read_cpu_temp(&sensors);
        let mut nvme_c = read_nvme_temp(&sensors);
        if cpu_c.is_none() || nvme_c.is_none() {
            sensors = SensorPaths::discover();
            if cpu_c.is_none() {
                cpu_c = read_cpu_temp(&sensors);
            }
            if nvme_c.is_none() {
                nvme_c = read_nvme_temp(&sensors);
            }
        }
        let (gpu_c, gpu_w) = read_gpu_metrics();

        let tracked = discover_target_pids(own_pid, my_uid);
        throttled_pids.retain(|pid| Path::new(&format!("/proc/{pid}")).exists());

        let is_kill = cpu_c.is_some_and(|t| t >= thresholds.cpu_kill)
            || gpu_c.is_some_and(|t| t >= thresholds.gpu_kill)
            || nvme_c.is_some_and(|t| t >= thresholds.nvme_kill);

        let is_throttle = cpu_c.is_some_and(|t| t >= thresholds.cpu_throttle)
            || gpu_c.is_some_and(|t| t >= thresholds.gpu_throttle)
            || nvme_c.is_some_and(|t| t >= thresholds.nvme_throttle);

        let is_warn = cpu_c.is_some_and(|t| t >= thresholds.cpu_warn)
            || gpu_c.is_some_and(|t| t >= thresholds.gpu_warn)
            || nvme_c.is_some_and(|t| t >= thresholds.nvme_warn);

        let cooled_below_hysteresis = cpu_c.is_none_or(|t| t <= thresholds.cpu_hysteresis)
            && gpu_c.is_none_or(|t| t <= thresholds.gpu_hysteresis)
            && nvme_c.is_none_or(|t| t <= thresholds.nvme_hysteresis);

        let prev_state = state;
        if is_kill {
            state = GuardState::Killed;
            eprintln!(
                "[flact-guard] EMERGENCY KILL triggered! cpu={:?} gpu={:?} nvme={:?}",
                cpu_c, gpu_c, nvme_c
            );
            resume_all(&mut throttled_pids);
            for &pid in &tracked {
                eprintln!("[flact-guard] SIGTERM pid={pid}");
                send_signal(pid, SIGTERM);
            }
            if !tracked.is_empty() {
                thread::sleep(Duration::from_secs(3));
                for &pid in &tracked {
                    if Path::new(&format!("/proc/{pid}")).exists() {
                        eprintln!("[flact-guard] SIGKILL pid={pid}");
                        send_signal(pid, SIGKILL);
                    }
                }
            }
        } else if is_throttle {
            state = GuardState::Throttled;
            for &pid in &tracked {
                if throttled_pids.insert(pid) {
                    if send_signal(pid, SIGSTOP) {
                        eprintln!(
                            "[flact-guard] SIGSTOP pid={pid} (cpu={:?} gpu={:?} nvme={:?})",
                            cpu_c, gpu_c, nvme_c
                        );
                    }
                }
            }
        } else if state == GuardState::Throttled && !cooled_below_hysteresis {
            // Stay throttled until hysteresis is satisfied; also stop newly spawned tracked PIDs
            for &pid in &tracked {
                if throttled_pids.insert(pid) {
                    let _ = send_signal(pid, SIGSTOP);
                }
            }
        } else {
            if !throttled_pids.is_empty() {
                eprintln!(
                    "[flact-guard] Cooled below hysteresis (cpu={:?} gpu={:?} nvme={:?}), resuming",
                    cpu_c, gpu_c, nvme_c
                );
                resume_all(&mut throttled_pids);
            }
            state = if is_warn { GuardState::Warn } else { GuardState::Ok };
        }

        if state != prev_state || tick % 60 == 0 {
            eprintln!(
                "[flact-guard] state={} cpu={}C gpu={}C ({}W) nvme={}C tracked={:?}",
                state.as_str(),
                fmt_opt(cpu_c),
                fmt_opt(gpu_c),
                fmt_opt(gpu_w),
                fmt_opt(nvme_c),
                tracked
            );
        }

        let ts_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut throttled_vec: Vec<i32> = throttled_pids.iter().copied().collect();
        throttled_vec.sort_unstable();
        write_status_json(
            &out_dir,
            ts_unix,
            cpu_c,
            gpu_c,
            gpu_w,
            nvme_c,
            state,
            &throttled_vec,
            &tracked,
            thresholds,
        );

        tick += 1;
        thread::sleep(Duration::from_secs(1));
    }

    if !throttled_pids.is_empty() {
        eprintln!("[flact-guard] shutdown requested, resuming throttled processes");
        resume_all(&mut throttled_pids);
    }
    eprintln!("[flact-guard] exited cleanly");
}
