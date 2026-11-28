; --- AsmBinHeader Offsets ----------------------------------------------------
%define HDR_MAGIC 0x00
%define HDR_VERSION 0x04
%define HDR_TOTAL_SIZE 0x08
%define HDR_FLAGS 0x10
%define HDR_VOCAB_SIZE 0x14
%define HDR_HIDDEN_SIZE 0x18
%define HDR_INTERM_SIZE 0x1C
%define HDR_NUM_LAYERS 0x20
%define HDR_FULL_ATTN_MASK 0x24
%define HDR_EOS_TOKEN_ID 0x4C
%define HDR_OFF_BPE_BYTE_MAP 0x50
%define HDR_OFF_VOCAB_ENTRIES 0x58
%define HDR_OFF_VOCAB_STRINGS 0x60
%define HDR_OFF_BPE_HASH 0x68
%define HDR_BPE_HASH_BITS 0x70
%define HDR_OFF_LAYER_DESCS 0x78
%define HDR_OFF_EMBED_Q8 0x80
%define HDR_OFF_FINAL_NORM 0x88
%define HDR_OFF_MTP_BLOCK 0x90
; --- BpeMergeSlot (16 bytes) & Hash Constant ---------------------------------
%define BPE_SLOT_KEY 0x00
%define BPE_SLOT_RANK 0x08
%define BPE_SLOT_MERGED_ID 0x0C
%define BPE_HASH_MULT 0x9E3779B97F4A7C15
; --- LayerDesc (128 bytes: index = layer_idx << 7) ---------------------------
%define LYR_INPUT_NORM 0x00
%define LYR_POST_ATTN_NORM 0x08
%define LYR_MLP_GATE_Q8 0x10
%define LYR_MLP_UP_Q8 0x18
%define LYR_MLP_DOWN_Q8 0x20
; Full GQA union
%define LYR_GQA_Q_Q8 0x28
%define LYR_GQA_K_Q8 0x30
%define LYR_GQA_V_Q8 0x38
%define LYR_GQA_O_Q8 0x40
%define LYR_GQA_Q_NORM 0x48
%define LYR_GQA_K_NORM 0x50
; Gated DeltaNet union
%define LYR_DN_IN_QKVZ_Q8 0x28
%define LYR_DN_IN_BA_Q8 0x30
%define LYR_DN_CONV1D_W 0x38
%define LYR_DN_A_LOG 0x40
%define LYR_DN_DT_BIAS 0x48
%define LYR_DN_NORM_W 0x50
%define LYR_DN_OUT_Q8 0x58
