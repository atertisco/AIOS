; appdata.inc - read/write data of the application layer (.data section)
section .data
align 64
; --- UEFI handles / globals ---
image_handle: dq 0
sys_table: dq 0
bs: dq 0
conout: dq 0
conin: dq 0
lip_ptr: dq 0
sfs_ptr: dq 0
root_ptr: dq 0
file_ptr: dq 0
read_size: dq 0
model_base: dq 0
model_size: dq 0
arena_base: dq 0
ids_ptr: dq 0
seen_ptr: dq 0
tsc_per_100ms: dq 0
gen_t0: dq 0
gen_dt: dq 0
rng: dq 0x9E3779B97F4A7C15
key_evt: dq 0
key_idx: dq 0
n_workers: dd 1
last_pct: dd 0xFFFFFFFF
vocab: dd 0
pos: dd 0
n_ids: dd 0
nl_id: dd 0
gen_count: dd 0
out16_n: dd 0
u8_acc: dd 0
u8_left: dd 0
pen_n: dd 0
greedy: dd 0
top_k: dd 20
top_p: dd 0.8
inv_temp: dd 1.4285714 ; 1 / 0.7
presence: dd 1.5
f_neg_inf: dd 0xFF800000
f_inv_2p24: dd 5.9604645e-8
f_1000: dd 1000.0
key_buf: dw 0, 0
gc_active: dd 0
gc_w: dd 0
gc_h: dd 0
gc_ppsl: dd 0
gc_stride: dd 0
gc_s: dd 1
gc_cw: dd 8
gc_ch: dd 16
gc_cols: dd 80
gc_rows: dd 25
gc_col: dd 0
gc_row: dd 0
gc_mx: dd 0
gc_my: dd 0
gc_fb: dq 0
gc_sh: dq 0
gc_hist: dq 0
gc_base: dd 0
gc_view: dd 0
bw_area: dd 0
bw_idx: dd -1
gop_ptr: dq 0
gop_sz: dq 0
gop_info: dq 0
tx_cols: dq 0
tx_rows: dq 0
align 8
guid_loaded_image:
dd 0x5b1b31a1
dw 0x9562, 0x11d2
db 0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b
guid_gop:
dd 0x9042a9de
dw 0x23dc, 0x4a38
db 0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a
guid_sfs:
dd 0x964e5b22
dw 0x6459, 0x11d2
db 0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b
align 2
sysname_utf16:
dw 's','y','s','t','e','m','.','t','x','t', 0
filename_utf16:
dw 'q','w','e','n','3','5','.','a','s','m','b','i','n', 0
; --- strings ---
s_banner: db "AIOS - Alexandru Tertisco (c) 2026 - Model: Qwen3.5-0.8B bare-metal UEFI engine (NASM)", 10, 0
s_nocpu: db "ERROR: CPU needs AVX2, FMA, F16C and XSAVE. Press a key.", 10, 0
s_mp: db "Multi-core: ", 0
s_mp2: db " workers", 10, 0
s_loading: db "Loading qwen35.asmbin from the boot volume...", 10, 0
s_progress: db 13, "  loading ", 0
s_pct: db "%  ", 0
s_loaded: db 10, "Model loaded.", 10, 0
s_ready: db "Ready. Type a message, or /help.", 10, 0
s_prompt: db 10, "you> ", 0
s_fatal: db "Fatal error - press a key to exit.", 10, 0
s_ctxfull: db "[context full - history cleared]", 10, 0
s_stopped: db 10, "[stopped]", 0
s_cleared: db "[history cleared]", 10, 0
s_greedy: db "[greedy decoding]", 10, 0
s_sample: db "[sampling: temp 0.7, top-k 20, top-p 0.8, presence 1.5]", 10, 0
s_stat1: db 10, "[", 0
s_stat2: db " tokens, ", 0
s_stat3: db " tok/s]", 10, 0
s_dot: db ".", 0
s_grid: db "Console grid: ", 0
s_x: db "x", 0
s_mode_pre: db "  mode ", 0
s_colon: db ": ", 0
s_cur: db " *", 0
s_rparen: db ")", 10, 0
s_gfont: db "  (font scale ", 0
s_zero: db "0", 0
s_minus: db "-", 0
s_pid: db "  id ", 0
s_plogit: db "  logit ", 0
s_space: db " ", 0
s_crlf: db 10, 0
s_nl: db 10
s_nlnl: db 10, 10
s_system: db "system", 10, 0
s_user: db "user", 10
s_assistant: db "assistant", 10
s_help: db "AIOS commands:", 10
db "  /help               this list", 10
db "  /clear              forget the conversation (the system prompt stays)", 10
db "  /greedy             always take the most likely token: repeatable answers", 10
db "  /sample             random sampling again (temp 0.7, top-k 20, top-p 0.8)", 10
db "  /max [N]            show or set the longest reply, 16 to 4096 tokens (default 2048)", 10
db "  /system [text|off]  show, replace or remove the system prompt (resets the chat)", 10
db "  /ip [a.b.c.d]       show or set the IP address used for UDP chat on port 9000", 10
db "  /font N             text size 1 to 8 (clears the screen)", 10
db "  /mode [N]           list the video modes, or switch to mode N", 10
db "  /tok <text>         show the token ids of <text>", 10
db "  /say <id>           show the text of one token id", 10
db "  /probe <id>         top-5 next tokens after a single token (debug)", 10
db "  /top5 <text>        top-5 next tokens for a chat prompt (debug)", 10
db "  /quit               return to the firmware", 10
db "Keys: Esc stops a reply; PgUp, PgDn, Home, End and the arrow keys scroll back.", 10
db "Any other line is sent to the model as a chat message.", 10, 0
e_fs: db "ERROR: boot volume / file system not available", 10, 0
e_open: db "ERROR: qwen35.asmbin not found in the root of the boot volume", 10, 0
e_read: db "ERROR: read failure while loading the model", 10, 0
e_magic: db "ERROR: qwen35.asmbin has a bad magic number", 10, 0
e_mem: db "ERROR: out of memory (need ~1.1 GiB free)", 10, 0
c_quit: db "/quit", 0
c_clear: db "/clear", 0
c_greedy: db "/greedy", 0
c_sample: db "/sample", 0
c_tok: db "/tok ", 0
c_say: db "/say ", 0
c_probe: db "/probe ", 0
c_font: db "/font ", 0
c_mode: db "/mode", 0
c_top5: db "/top5 ", 0
align 64
hdr_tmp: times 4096 db 0
line_buf: times 2048 db 0
numbuf: times 16 db 0
out16: times 2048 dw 0
tmp_ids: times 2048 dd 0
pen_list: times 4096 dd 0
cand_val: times 72 dd 0
cand_id: times 72 dd 0
align 32
probs: times 72 dd 0

; ---- network (net.asm) -------------------------------------------------------
align 8
guid_snp:
dd 0xa19832b9
dw 0xac25, 0x11d3
db 0x9a, 0x2d, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d
guid_pciio:
dd 0x4cf5b200
dw 0x68b8, 0x4ca5
db 0x9e, 0xec, 0xb2, 0x3e, 0x3f, 0x50, 0x02, 0x9a
snp_ptr: dq 0
net_on: dq 0
net_timer: dq 0
net_evts: dq 0, 0
net_nh: dq 0
net_hbuf: dq 0
net_rx_size: dq 0
net_tx_recycled: dq 0
net_local_ip: dd LOCAL_IP_LE
net_peer_ip: dd 0
net_local_mac: times 6 db 0
net_peer_mac: times 6 db 0
net_peer_port: dw 0
net_ip_id: dw 1
net_peer_valid: db 0
net_reply: db 0
net_tried: db 0
net_eot: db 4
net_out_n: dd 0
c_ip: db "/ip", 0
s_net_pre: db "[net] ", 0
s_net_a: db "Net: UDP chat on ", 0
s_net_b: db ":9000  (send a line, the reply streams back; 0x04 ends it)", 10, 0
s_net_none: db "Net: no network interface found", 10, 0
align 64
net_rx_buf: times 1536 db 0
net_tx_buf: times 1536 db 0
net_out: times 1600 db 0
net_dbg_st: dq 0
net_dbg_n: dd 0
s_dbg: db " T", 0
net_dbg_keep: dq 0
s_dbgr: db " R", 0
net_ebuf: dq 0
net_ecnt: dq 0
net_pend: db 0
sys_len: dd 0
prompt_len: dd 0
c_system: db "/system", 0
c_off: db "off", 0
s_sys_a: db 10, "System prompt: ", 0
s_sys_b: db " bytes (system.txt)", 10, 0
s_sys_none: db "(no system prompt)", 10, 0
s_sys_set: db "System prompt set; conversation reset.", 10, 0
s_sys_off: db "System prompt cleared; conversation reset.", 10, 0
align 16
sys_buf: times 3100 db 0
max_new: dd 2048
c_max: db "/max", 0
s_max_a: db "Longest reply: ", 0
s_max_b: db " tokens", 10, 0
section .text ; keep this the LAST line: everything above is read/write data
