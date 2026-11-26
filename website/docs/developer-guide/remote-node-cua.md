# Remote Cua

Use the standalone `node_client/hermes_node_client.py` entrypoint, not the older
`scripts/hermes_node_client.py`. No full Hermes install is needed on the desktop.

On Windows, install the official cua-driver binary only after operator approval:
https://cua.ai/docs/cua-driver . Launch its compatible daemon in the logged-in
interactive console/RDP session (not Session 0): `cua-driver serve`.
Check `cua-driver --version`, `status`, `doctor`, and `describe get_window_state`.
The node never installs, starts, restarts, or stops that daemon.
Launch the updated standalone node using its existing connection/token settings
plus `--allow-cua --cua-driver C:\absolute\path\cua-driver.exe`.
`--allow-computer-use` and an adjacent legacy handler remain independent.

The node tool is now unambiguously `node_computer_use`; legacy action names and
absolute coordinates still use `backend=legacy` (default, potentially foreground).
For Cua, use `backend=cua`, `node_id=main`, `list_windows`, then `capture` with exact
`pid`/`window_id`; use its opaque `element_token` for `click`/`type`. An explicit
`node_id` on `node_computer_use` selects only that desktop, even in workspace
replace mode. Omit it to use the active workspace's node in replace mode. Pass
the same node ID for acquire, capture, input, and release. The target must be
connected and advertise the selected backend; there is no fallback to another
node. This does not move file or terminal work.
The trusted tool context supplies the session, never a model-selected public label.
Remote Cua uses background input for actions without a foreground route. It
refuses unsupported schemas, stale or wrong-scope handles, missing drivers, and
legacy pixel parameters. There is no automatic fallback.
`key` with `keys=Enter` defaults to foreground input on Windows via the Hermes
tool; specify `delivery_mode=background` to opt out. Acquire the desktop and
capture the exact target in the same turn;
the window must already be in front when the node sends Enter. The request
requires one live human approval, even if ordinary approvals are disabled.
Generic node RPC cannot request it; the API consumes a one-use receipt from the
approved tool call in the same API process. Non-Windows nodes, other keys,
other windows and automatic focus changes are not supported by this route.
Every delivered input returns raw `action_result` and a fresh exact-window
`capture`; inspect its postcondition before retrying. `verified=false` and
`effect=unverifiable` are preserved, not promoted to task success.
Captures retain driver `elements`; `mode=ax` omits pixels. PNG captures up to
5 MiB are staged under the active profile's `cache/node-media/` directory.
The tool returns `screenshot_path` instead of base64, allowing local vision
and an explicit `MEDIA:/path` reply without inflating model history.
This route does not synthesize numbered screenshot overlays or run another model.

Compatibility: use CLI `call`/`describe`, explicit named CLI sessions, and input
`target` objects. Select the advertised observation schema: Windows 0.34.1 uses
`include_accessibility_tree`, while other versions may offer `tree_format`.
The handler probes those actual schemas rather than accepting a version number.
Linux temporary-driver/standalone/dispatch tests are not Windows GUI proof.
