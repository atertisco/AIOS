; =============================================================================
; net.asm - UEFI Simple Network Protocol UDP chat (ARP + IPv4 + UDP, port 9000).
; A UDP datagram sent to <ip>:9000 is treated as a typed line; the reply is streamed back
; to the sender in datagrams (one per generated token); a single 0x04 byte ends the reply.
; The local IP is static (default 10.0.2.15 = QEMU user networking); change it with /ip.
; =============================================================================
%define SNP_START 0x08
%define SNP_INITIALIZE 0x18
%define SNP_RECEIVE_FILTERS 0x30
%define SNP_GET_STATUS 0x58
%define SNP_TRANSMIT 0x60
%define SNP_RECEIVE 0x68
%define SNP_MODE 0x78
%define SNP_MODE_STATE 0x00
%define SNP_MODE_CUR_ADDR 0x228
%define SNP_RX_UNICAST 0x01
%define SNP_RX_BROADCAST 0x04
%define SNP_RX_PROMISCUOUS 0x08
%define BS_CREATE_EVENT 0x50
%define BS_SET_TIMER 0x58
%define BS_CONNECT_CONTROLLER 0x108
%define BS_DISCONNECT_CONTROLLER 0x110
%define BS_OPEN_PROTOCOL_INFO 0x128
%define BS_LOCATE_HANDLE_BUFFER 0x138
%define ETH_TYPE_IPV4_LE 0x0008
%define ETH_TYPE_ARP_LE 0x0608
%define ARP_OP_REQ_LE 0x0100
%define ARP_OP_REP_LE 0x0200
%define UDP_PORT_BE_LE 0x2823
%define LOCAL_IP_LE 0x0F02000A

; net_connect_all: rbx = BootServices. Connect drivers to every PCI device so a NIC gets its SNP.
; Recursive only on the second attempt (real UNDI NICs need the extra layer; virtio does not).
net_connect_all:
push rsi
push rdi
push r13
sub rsp, 0x30
mov ecx, 2 ; ByProtocol
lea rdx, [guid_pciio]
xor r8d, r8d
lea r9, [net_nh]
lea rax, [net_hbuf]
mov [rsp + 0x20], rax
call [rbx + BS_LOCATE_HANDLE_BUFFER]
test rax, rax
jnz .d
xor r13d, r13d
.l:
cmp r13, [net_nh]
jae .d
mov rax, [net_hbuf]
mov rcx, [rax + r13*8]
xor edx, edx
xor r8d, r8d
xor r9d, r9d
cmp byte [net_tried], 2
jb .nr
mov r9d, 1
.nr:
call [rbx + BS_CONNECT_CONTROLLER]
inc r13
jmp .l
.d:
add rsp, 0x30
pop r13
pop rdi
pop rsi
ret

; net_detach_stack: rbx = BootServices. Disconnect the firmware network stack (MNP) from the SNP
; handle; otherwise its timer polls the NIC and swallows our packets. Leaves snp_ptr set.
net_detach_stack:
push rsi
push rdi
push r13
push r14
sub rsp, 0x38
mov ecx, 2 ; ByProtocol
lea rdx, [guid_snp]
xor r8d, r8d
lea r9, [net_nh]
lea rax, [net_hbuf]
mov [rsp + 0x20], rax
call [rbx + BS_LOCATE_HANDLE_BUFFER]
test rax, rax
jnz .d
mov rax, [net_hbuf]
mov r13, [rax]
mov rcx, r13
lea rdx, [guid_snp]
lea r8, [net_ebuf]
lea r9, [net_ecnt]
call [rbx + BS_OPEN_PROTOCOL_INFO]
test rax, rax
jnz .hp
xor r14d, r14d
.l:
cmp r14, [net_ecnt]
jae .hp
imul rax, r14, 24 ; entry: AgentHandle, ControllerHandle, Attributes(4), OpenCount(4)
mov rsi, [net_ebuf]
add rsi, rax
test dword [rsi + 16], 0x10 ; BY_DRIVER
jz .next
mov rcx, r13
mov rdx, [rsi]
xor r8d, r8d
call [rbx + BS_DISCONNECT_CONTROLLER]
.next:
inc r14
jmp .l
.hp:
mov rcx, r13
lea rdx, [guid_snp]
lea r8, [snp_ptr]
call [rbx + BS_HANDLE_PROTOCOL]
.d:
add rsp, 0x38
pop r14
pop r13
pop rdi
pop rsi
ret

; net_init: RCX = BootServices*; EAX = 0 ok
net_init:
push rbx
push r12
sub rsp, 0x38
mov rbx, rcx
.locate:
lea rcx, [guid_snp]
xor edx, edx
lea r8, [snp_ptr]
call [rbx + BS_LOCATE_PROTOCOL]
test rax, rax
jz .found
cmp byte [net_tried], 2
jae .fail
inc byte [net_tried]
call net_connect_all
jmp .locate
.found:
call net_detach_stack
mov r12, [snp_ptr]
mov rax, [r12 + SNP_MODE]
mov ebx, [rax + SNP_MODE_STATE]
cmp ebx, 0
jne .check_init
mov rcx, r12
call [r12 + SNP_START]
test rax, rax
jnz .fail
.check_init:
cmp ebx, 2
jae .set_filters
mov rcx, r12
xor edx, edx
xor r8d, r8d
call [r12 + SNP_INITIALIZE]
test rax, rax
jnz .fail
.set_filters:
mov rcx, r12
mov edx, SNP_RX_UNICAST | SNP_RX_BROADCAST
xor r8d, r8d
xor r9d, r9d
mov qword [rsp + 0x20], 0
mov qword [rsp + 0x28], 0
call [r12 + SNP_RECEIVE_FILTERS]
test rax, rax
jz .filters_ok
mov rcx, r12
mov edx, SNP_RX_PROMISCUOUS
xor r8d, r8d
xor r9d, r9d
mov qword [rsp + 0x20], 0
mov qword [rsp + 0x28], 0
call [r12 + SNP_RECEIVE_FILTERS]
.filters_ok:
mov rax, [r12 + SNP_MODE]
mov ecx, [rax + SNP_MODE_CUR_ADDR]
mov [net_local_mac], ecx
mov cx, [rax + SNP_MODE_CUR_ADDR + 4]
mov [net_local_mac + 4], cx
xor eax, eax
add rsp, 0x38
pop r12
pop rbx
ret
.fail:
mov qword [snp_ptr], 0
mov eax, 1
add rsp, 0x38
pop r12
pop rbx
ret

; -----------------------------------------------------------------------------
; Internal Helper: net_tx_raw (Transmit full Ethernet frame & reclaim TX buf)
; IN: RCX = frame_ptr, EDX = frame_len (min 60 bytes recommended)
; -----------------------------------------------------------------------------
net_tx_raw:
push rbx
sub rsp, 0x40 ; 16-byte aligned; shadow + 3 stack args
mov rbx, [snp_ptr]
test rbx, rbx
jz .done
; SNP->Transmit(This, HeaderSize=0, BufferSize, Buffer, NULL, NULL, NULL)
mov r8, rdx ; arg3: BufferSize
mov r9, rcx ; arg4: Buffer
mov rcx, rbx ; arg1: This
xor edx, edx ; arg2: HeaderSize = 0 (we built Eth hdr)
mov qword [rsp + 0x20], 0 ; arg5: SrcAddr = NULL
mov qword [rsp + 0x28], 0 ; arg6: DestAddr = NULL
mov qword [rsp + 0x30], 0 ; arg7: Protocol = NULL
call [rbx + SNP_TRANSMIT]
test rax, rax
jnz .done
; Poll SNP->GetStatus until UNDI recycles our TX buffer (prevents ring leak)
mov r10d, 1000000
.reclaim:
mov qword [net_tx_recycled], 0
mov rcx, rbx
xor rdx, rdx ; InterruptStatus = NULL
lea r8, [net_tx_recycled] ; TxBuf
call [rbx + SNP_GET_STATUS]
cmp qword [net_tx_recycled], 0
jne .done
pause
dec r10d
jnz .reclaim
.done:
add rsp, 0x40
pop rbx
ret
; -----------------------------------------------------------------------------
; 2. net_poll_udp: Poll NIC once; auto-reply to ARP; return UDP prompt payload
; IN: RCX = uint8_t *out_payload
; RDX = uint64_t max_len
; OUT: RAX = payload_len (0 if no UDP packet arrived for our port)
; -----------------------------------------------------------------------------
net_poll_udp:
push rbx
push rsi
push rdi
push r12
sub rsp, 0x48 ; 16-byte aligned; shadow + 3 stack args
mov rdi, rcx ; RDI = out_payload
mov r12, rdx ; R12 = max_len
mov rbx, [snp_ptr]
test rbx, rbx
jz .no_pkt
mov qword [net_rx_size], 1518
mov rcx, rbx ; This
xor edx, edx ; HeaderSize = NULL
lea r8, [net_rx_size] ; BufferSize
lea r9, [net_rx_buf] ; Buffer
mov qword [rsp + 0x20], 0 ; SrcAddr = NULL
mov qword [rsp + 0x28], 0 ; DestAddr = NULL
mov qword [rsp + 0x30], 0 ; Protocol = NULL
call [rbx + SNP_RECEIVE]
%ifdef NETDBG
mov [net_dbg_st], rax
%endif
test rax, rax
jnz .no_pkt
cmp qword [net_rx_size], 42
jb .no_pkt
%ifdef NETDBG
mov [net_dbg_keep], rsi
lea rsi, [s_dbgr]
call puts
mov eax, dword [net_rx_size]
call print_u32
lea rsi, [s_dbgr]
call puts
movzx eax, word [net_rx_buf + 12]
call print_u32
%endif
lea rsi, [net_rx_buf]
movzx eax, word [rsi + 12] ; EtherType
cmp ax, ETH_TYPE_ARP_LE
je .handle_arp
cmp ax, ETH_TYPE_IPV4_LE
je .handle_ipv4
jmp .no_pkt
; --- ARP Request -> Build & Send 60-byte ARP Reply ---------------------------
.handle_arp:
cmp word [rsi + 20], ARP_OP_REQ_LE ; Must be ARP Request (1)
jne .no_pkt
mov eax, [net_local_ip]
cmp [rsi + 38], eax ; Target IP == our IP?
jne .no_pkt
lea rdi, [net_tx_buf]
; Zero 60-byte frame
xor eax, eax
mov ecx, 15
rep stosd
lea rdi, [net_tx_buf]
; Ethernet header: Dst = requester MAC, Src = our MAC, Type = ARP
mov eax, [rsi + 6]
mov [rdi + 0], eax
mov ax, [rsi + 10]
mov [rdi + 4], ax
mov eax, [net_local_mac]
mov [rdi + 6], eax
mov ax, [net_local_mac + 4]
mov [rdi + 10], ax
mov word [rdi + 12], ETH_TYPE_ARP_LE
; ARP body: HTYPE=1, PTYPE=0x0800, HLEN=6, PLEN=4, OPER=2 (Reply)
mov dword [rdi + 14], 0x00080100
mov word [rdi + 18], 0x0406
mov word [rdi + 20], ARP_OP_REP_LE
; SHA = our MAC, SPA = our IP
mov eax, [net_local_mac]
mov [rdi + 22], eax
mov ax, [net_local_mac + 4]
mov [rdi + 26], ax
mov eax, [net_local_ip]
mov [rdi + 28], eax
; THA = requester MAC, TPA = requester IP
mov eax, [rsi + 22]
mov [rdi + 32], eax
mov ax, [rsi + 26]
mov [rdi + 36], ax
mov eax, [rsi + 28]
mov [rdi + 38], eax
lea rcx, [net_tx_buf]
mov edx, 60
call net_tx_raw
jmp .no_pkt
; --- IPv4 + UDP Packet -> Save Peer & Extract Payload ------------------------
.handle_ipv4:
cmp byte [rsi + 14], 0x45 ; IPv4, IHL = 5 (20 bytes)
jne .no_pkt
cmp byte [rsi + 23], 17 ; Protocol = UDP (17)
jne .no_pkt
mov eax, [net_local_ip]
cmp [rsi + 30], eax ; Dst IP == our IP?
jne .no_pkt
cmp word [rsi + 36], UDP_PORT_BE_LE ; Dst Port == 9000?
jne .no_pkt
; Save peer MAC, IP, and UDP source port for token replies
mov eax, [rsi + 6]
mov [net_peer_mac], eax
mov ax, [rsi + 10]
mov [net_peer_mac + 4], ax
mov eax, [rsi + 26]
mov [net_peer_ip], eax
mov ax, [rsi + 34]
mov [net_peer_port], ax
mov byte [net_peer_valid], 1
; Extract UDP payload length = ntohs(udp.len) - 8
movzx eax, word [rsi + 38]
xchg al, ah
sub eax, 8
jle .no_pkt
; Clamp length against received frame size and caller buffer
mov rcx, [net_rx_size]
sub rcx, 42
cmp rax, rcx
cmova rax, rcx
cmp rax, r12
cmova rax, r12
; Copy payload into caller buffer
mov rcx, rax
add rsi, 42
rep movsb
jmp .ret
.no_pkt:
xor eax, eax
.ret:
add rsp, 0x48
pop r12
pop rdi
pop rsi
pop rbx
ret
; -----------------------------------------------------------------------------
; 3. net_send_udp: Stream a token/chunk back to the last UDP peer
; IN: RCX = const uint8_t *payload, EDX = uint32_t payload_len (<= 1472)
; -----------------------------------------------------------------------------
net_send_udp:
cmp byte [net_peer_valid], 0
je .skip
cmp edx, 1472
ja .skip
push rbx
push rsi
push rdi
sub rsp, 0x20 ; 16-byte aligned + 32B shadow
mov rsi, rcx ; RSI = payload
mov ebx, edx ; EBX = payload_len
lea rdi, [net_tx_buf]
; Ethernet header (14 B)
mov eax, [net_peer_mac]
mov [rdi + 0], eax
mov ax, [net_peer_mac + 4]
mov [rdi + 4], ax
mov eax, [net_local_mac]
mov [rdi + 6], eax
mov ax, [net_local_mac + 4]
mov [rdi + 10], ax
mov word [rdi + 12], ETH_TYPE_IPV4_LE
; IPv4 header (20 B)
mov byte [rdi + 14], 0x45 ; Version 4, IHL 5
mov byte [rdi + 15], 0x00 ; DSCP/ECN
lea eax, [ebx + 28] ; IP Total Length = 20 + 8 + payload
xchg al, ah
mov [rdi + 16], ax
mov ax, [net_ip_id]
inc word [net_ip_id]
mov [rdi + 18], ax
mov word [rdi + 20], 0x0040 ; Don't Fragment
mov byte [rdi + 22], 64 ; TTL
mov byte [rdi + 23], 17 ; Protocol = UDP
mov word [rdi + 24], 0 ; Checksum = 0 before calculation
mov eax, [net_local_ip]
mov [rdi + 26], eax
mov eax, [net_peer_ip]
mov [rdi + 30], eax
; RFC 1071 IPv4 header checksum (endian-independent 1's complement sum)
xor eax, eax
xor ecx, ecx
.cksum_loop:
movzx edx, word [rdi + 14 + rcx*2]
add eax, edx
inc ecx
cmp ecx, 10
jb .cksum_loop
mov edx, eax
shr edx, 16
and eax, 0xFFFF
add eax, edx
mov edx, eax
shr edx, 16
add eax, edx
not ax
mov [rdi + 24], ax
; UDP header (8 B; checksum = 0 is valid/optional for IPv4 UDP)
mov word [rdi + 34], UDP_PORT_BE_LE
mov ax, [net_peer_port]
mov [rdi + 36], ax
lea eax, [ebx + 8]
xchg al, ah
mov [rdi + 38], ax
mov word [rdi + 40], 0
; Copy payload at [rdi + 42]
lea rdi, [rdi + 42]
mov ecx, ebx
rep movsb
; Transmit (pad short frames to 60 bytes for strict Ethernet UNDI drivers)
lea edx, [ebx + 42]
cmp edx, 60
jae .do_tx
mov ecx, 60
sub ecx, edx
xor eax, eax
rep stosb
mov edx, 60
.do_tx:
lea rcx, [net_tx_buf]
call net_tx_raw
add rsp, 0x20
pop rdi
pop rsi
pop rbx
.skip:
ret

; net_setup: start the NIC, create the 20 ms poll timer, print the status line
net_setup:
PROLOGUE
mov rcx, [bs]
call net_init
test eax, eax
jnz .none
mov ecx, 0x80000000 ; EVT_TIMER
xor edx, edx
xor r8d, r8d
xor r9d, r9d
lea rax, [net_timer]
mov [rsp + 0x20], rax
BSCALL BS_CREATE_EVENT
test rax, rax
jnz .none
mov rcx, [net_timer]
mov edx, 1 ; TimerPeriodic
mov r8d, 200000 ; 20 ms in 100 ns units
BSCALL BS_SET_TIMER
test rax, rax
jnz .none
mov qword [net_on], 1
.none:
call net_print_status
EPILOGUE

net_print_status:
PROLOGUE
cmp qword [net_on], 0
jne .on
lea rsi, [s_net_none]
call puts
jmp .d
.on:
lea rsi, [s_net_a]
call puts
lea rbx, [net_local_ip]
xor r12d, r12d
.l:
movzx eax, byte [rbx + r12]
call print_u32
inc r12d
cmp r12d, 4
jae .e
lea rsi, [s_dot]
call puts
jmp .l
.e:
lea rsi, [s_net_b]
call puts
.d:
EPILOGUE

; net_parse_ip: RSI = "a.b.c.d" -> EAX = address (first octet in the low byte), 0 if malformed
net_parse_ip:
xor edx, edx
xor ecx, ecx
.oct:
xor eax, eax
xor r8d, r8d
.dig:
movzx r9d, byte [rsi]
sub r9d, '0'
cmp r9d, 9
ja .enddig
imul eax, eax, 10
add eax, r9d
cmp eax, 255
ja .bad
inc rsi
inc r8d
jmp .dig
.enddig:
test r8d, r8d
jz .bad
shl eax, cl
or edx, eax
cmp ecx, 24
je .done
cmp byte [rsi], '.'
jne .bad
inc rsi
add ecx, 8
jmp .oct
.done:
mov eax, edx
ret
.bad:
xor eax, eax
ret

; net_take_line: poll the NIC; EAX = length of a received line placed in line_buf (echoed), else 0
net_take_line:
PROLOGUE
mov r12d, 16
.try:
lea rcx, [line_buf]
mov edx, LINE_MAX - 4
call net_poll_udp
test eax, eax
jnz .got
dec r12d
jnz .try
%ifdef NETDBG
cmp dword [net_dbg_n], 6
jae .none
inc dword [net_dbg_n]
lea rsi, [s_dbg]
call puts
mov eax, dword [net_dbg_st]
call print_u32
%endif
jmp .none
.got:
mov ebx, eax
lea rsi, [line_buf]
.st:
test ebx, ebx
jz .none
movzx eax, byte [rsi + rbx - 1]
cmp eax, 10
je .strip
cmp eax, 13
jne .stripped
.strip:
dec ebx
jmp .st
.stripped:
mov byte [rsi + rbx], 0
cmp byte [rsi], '/'
jne .accept
cmp byte [rsi + 1], 'q' ; /quit, /mode, /font are not accepted from the network
je .none
cmp byte [rsi + 1], 'm'
je .none
cmp byte [rsi + 1], 'f'
je .none
.accept:
mov byte [net_reply], 0
lea rsi, [s_net_pre]
call puts
lea rsi, [line_buf]
.echo:
movzx eax, byte [rsi]
test eax, eax
jz .echoed
inc rsi
cmp eax, 0x80
jb .e1
mov eax, '?'
.e1:
call out_put_cp
jmp .echo
.echoed:
mov byte [net_pend], 1 ; main loop starts the reply after the echo newline
mov eax, ebx
jmp .d
.none:
xor eax, eax
.d:
EPILOGUE

; net_tap: EAX = code point produced by the console output path -> UTF-8 into net_out
net_tap:
PROLOGUE
mov ebx, eax
mov eax, [net_out_n]
cmp eax, 1200
jb .room
call net_flush_out
.room:
mov eax, [net_out_n]
lea rdi, [net_out]
add rdi, rax
cmp ebx, 0x80
jb .u1
cmp ebx, 0x800
jb .u2
cmp ebx, 0x10000
jb .u3
mov eax, ebx
shr eax, 18
or eax, 0xF0
mov [rdi], al
mov eax, ebx
shr eax, 12
and eax, 0x3F
or eax, 0x80
mov [rdi + 1], al
mov eax, ebx
shr eax, 6
and eax, 0x3F
or eax, 0x80
mov [rdi + 2], al
mov eax, ebx
and eax, 0x3F
or eax, 0x80
mov [rdi + 3], al
add dword [net_out_n], 4
jmp .d
.u3:
mov eax, ebx
shr eax, 12
or eax, 0xE0
mov [rdi], al
mov eax, ebx
shr eax, 6
and eax, 0x3F
or eax, 0x80
mov [rdi + 1], al
mov eax, ebx
and eax, 0x3F
or eax, 0x80
mov [rdi + 2], al
add dword [net_out_n], 3
jmp .d
.u2:
mov eax, ebx
shr eax, 6
or eax, 0xC0
mov [rdi], al
mov eax, ebx
and eax, 0x3F
or eax, 0x80
mov [rdi + 1], al
add dword [net_out_n], 2
jmp .d
.u1:
mov [rdi], bl
inc dword [net_out_n]
.d:
EPILOGUE

net_flush_out:
PROLOGUE
mov edx, [net_out_n]
test edx, edx
jz .d
mov dword [net_out_n], 0
lea rcx, [net_out]
call net_send_udp
.d:
EPILOGUE

; net_end_reply: flush what is pending and send the 0x04 end-of-reply datagram
net_end_reply:
PROLOGUE
cmp byte [net_reply], 0
je .d
call net_flush_out
mov byte [net_eot], 4
lea rcx, [net_eot]
mov edx, 1
call net_send_udp
mov byte [net_reply], 0
.d:
EPILOGUE
