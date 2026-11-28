// Hosted end-to-end test: mock UEFI firmware + toy .asmbin (4 layers, full 248,320 vocab, toy BPE merges)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <immintrin.h>
#include <sys/mman.h>
#define MS __attribute__((ms_abi))
typedef uint64_t U64; typedef uint16_t U16;
extern U64 MS efi_main(void* image, void* systab);
extern uint32_t n_ids,pos,gen_count; extern U64 arena_base;
static uint64_t rs=88172645463325252ULL;
static float rnd(void){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (float)((rs>>11)*(1.0/9007199254740992.0));}
static float gauss(void){float u=rnd()+1e-9f,v=rnd();return sqrtf(-2*logf(u))*cosf(6.2831853f*v);}
static float h2f(U16 h){return _cvtsh_ss(h);} static U16 f2h(float f){return _cvtss_sh(f,0);}
static void qblock(const float*s,uint8_t*d){float am=0;for(int i=0;i<32;i++){float a=fabsf(s[i]);if(a>am)am=a;}U16 dh=f2h(am/127.f);float dd=h2f(dh),inv=dd>0?1.f/dd:0;memcpy(d,&dh,2);for(int i=0;i<32;i++){int q=(int)lrintf(s[i]*inv);if(q>127)q=127;if(q<-127)q=-127;d[2+i]=(uint8_t)(int8_t)q;}}
#define L 4
#define V 248320
#define HID 1024
#define FFN 3584
static uint8_t* img; static size_t used=4096; static size_t cap=1u<<30;
static size_t put(const void*p,size_t n){used=(used+63)&~63ULL;size_t o=used;if(p)memcpy(img+o,p,n);used+=n;return o;}
static size_t qmat(float sigma,int rows,int nb){size_t n=(size_t)rows*nb*34;used=(used+63)&~63ULL;size_t o=used;used+=n;float t[32];
  for(int r=0;r<rows;r++)for(int k=0;k<nb;k++){for(int i=0;i<32;i++)t[i]=gauss()*sigma;qblock(t,img+o+((size_t)r*nb+k)*34);}return o;}
static size_t fvec(int n,float mu,float sd){float*f=malloc(n*4);for(int i=0;i<n;i++)f[i]=mu+sd*gauss();size_t o=put(f,n*4);free(f);return o;}
#define HASHBITS 19
static void build_model(const char*path){
  img=calloc(1,cap);
  size_t eo=qmat(0.5f,V,32);
  uint64_t d[L][16]; memset(d,0,sizeof d);
  for(int l=0;l<L;l++){int gqa=(l==3);
    d[l][0]=fvec(HID,1,0.1f);d[l][1]=fvec(HID,1,0.1f);d[l][2]=qmat(0.7f/32,FFN,32);d[l][3]=qmat(0.7f/32,FFN,32);d[l][4]=qmat(0.5f/60,HID,112);
    if(gqa){d[l][5]=qmat(0.7f/32,4096,32);d[l][6]=qmat(0.7f/32,512,32);d[l][7]=qmat(0.7f/32,512,32);d[l][8]=qmat(0.5f/45,HID,64);d[l][9]=fvec(256,1,0.1f);d[l][10]=fvec(256,1,0.1f);}
    else{d[l][5]=qmat(0.7f/32,8192,32);d[l][6]=qmat(0.7f/32,32,32);d[l][7]=fvec(4*6144,0,0.35f);d[l][8]=fvec(16,-1,0.7f);d[l][9]=fvec(16,-0.5f,1);d[l][10]=fvec(128,1,0.1f);d[l][11]=qmat(0.5f/45,HID,64);}}
  size_t fn=fvec(HID,1,0.1f);
  used=(used+63)&~63ULL; size_t desc=used; for(int l=0;l<L;l++)put(d[l],128);
  // tokenizer: byte map, vocab entries, strings, hash
  uint32_t bm[256];for(int i=0;i<256;i++)bm[i]=i; size_t o_bm=put(bm,sizeof bm);
  uint8_t*strs=malloc(8<<20);size_t sl=0; uint8_t*ent=calloc(V,8);
  const char*mer[5]={"he","ll","hell","hello"," hello"};
  for(int i=0;i<V;i++){uint32_t off=sl;uint16_t len=0,fl=0;char tmp[32];
    if(i<256){strs[sl++]=i;len=1;}
    else if(i<261){len=strlen(mer[i-256]);memcpy(strs+sl,mer[i-256],len);sl+=len;}
    else if(i>=248044&&i<=248069){const char*nm= i==248045?"<|im_start|>":i==248046?"<|im_end|>":i==248044?"<|endoftext|>":"<tag>";len=strlen(nm);memcpy(strs+sl,nm,len);sl+=len;fl=(i<=248046)?1:0;}
    else{len=snprintf(tmp,32,"w%d ",i);memcpy(strs+sl,tmp,len);sl+=len;}
    memcpy(ent+i*8,&off,4);memcpy(ent+i*8+4,&len,2);memcpy(ent+i*8+6,&fl,2);}
  size_t o_ve=put(ent,(size_t)V*8), o_vs=put(strs,sl);
  size_t nslots=1u<<HASHBITS; uint8_t*ht=malloc(nslots*16);memset(ht,0xFF,nslots*16);
  struct{uint32_t a,b,m;}mg[5]={{104,101,256},{108,108,257},{256,257,258},{258,111,259},{32,259,260}};
  for(uint32_t r=0;r<5;r++){uint64_t key=mg[r].a|((uint64_t)mg[r].b<<32);uint64_t s=(key*0x9E3779B97F4A7C15ULL)>>(64-HASHBITS);
    while(*(uint64_t*)(ht+s*16)!=~0ULL)s=(s+1)&(nslots-1);*(uint64_t*)(ht+s*16)=key;*(uint32_t*)(ht+s*16+8)=r;*(uint32_t*)(ht+s*16+12)=mg[r].m;}
  size_t o_ht=put(ht,nslots*16);
  uint32_t*h=(uint32_t*)img;h[0]=0x41353351;h[1]=1;h[5]=V;h[6]=HID;h[7]=FFN;h[8]=L;h[9]=0x8;h[0x4C/4]=248046;
  *(uint64_t*)(img+8)=used;*(uint64_t*)(img+0x50)=o_bm;*(uint64_t*)(img+0x58)=o_ve;*(uint64_t*)(img+0x60)=o_vs;*(uint64_t*)(img+0x68)=o_ht;*(uint32_t*)(img+0x70)=HASHBITS;
  *(uint64_t*)(img+0x78)=desc;*(uint64_t*)(img+0x80)=eo;*(uint64_t*)(img+0x88)=fn;
  FILE*f=fopen(path,"wb");fwrite(img,1,used,f);fclose(f);printf("toy model written: %.1f MiB\n",used/1048576.0);
}
// ---------------- mock UEFI ----------------
static const char*model_path; static FILE*mf;
static const char*script; static size_t sp=0;
static int allocs=0;
static U64 MS m_alloc(U64 type,U64 mt,U64 pages,U64*addr){void*p=mmap(0,pages*4096,3,0x22,-1,0);*addr=(U64)p;allocs++;return p==MAP_FAILED;}
static int avail=0,polls=0;
static U64 MS m_wait(U64 n,void*ev,U64*idx){avail=1;polls=0;return 0;}
static U64 MS m_stall(U64 us){struct timespec t={0,(long)us*1000};nanosleep(&t,0);return 0;}
static U64 MS m_wd(U64 a,U64 b,U64 c,void*d){return 0;}
static void* lip[8]; static void* sfs[2]; static void* root[8]; static void* file[8];
static U64 MS f_open(void*t,void**nh,U16*name,U64 mode,U64 attr){char n[64];int i=0;for(;name[i]&&i<63;i++)n[i]=name[i];n[i]=0;if(strcmp(n,"qwen35.asmbin")){return 0x8000000000000000ULL|14;}mf=fopen(model_path,"rb");*nh=file;return mf?0:1;}
static U64 MS f_close(void*t){return 0;}
static U64 MS f_read(void*t,U64*sz,void*buf){*sz=fread(buf,1,*sz,mf);return 0;}
static U64 MS f_setpos(void*t,U64 p){fseek(mf,p,SEEK_SET);return 0;}
static U64 MS sfs_open(void*t,void**r){*r=root;return 0;}
static U64 MS m_handle(void*h,uint32_t*guid,void**out){if(guid[0]==0x5b1b31a1){lip[3]=(void*)0x1234;*out=lip;return 0;}if(guid[0]==0x964e5b22){*out=sfs;return 0;}return 1;}
static U64 MS co_out(void*t,U16*s){for(;*s;s++){uint32_t c=*s;if(c==13)continue;if(c==8){putchar(8);continue;}
    if(c>=0xD800&&c<0xDC00&&s[1]>=0xDC00){c=0x10000+((c-0xD800)<<10)+(s[1]-0xDC00);s++;}
    if(c<0x80)putchar(c);else if(c<0x800){putchar(0xC0|(c>>6));putchar(0x80|(c&0x3F));}else if(c<0x10000){putchar(0xE0|(c>>12));putchar(0x80|((c>>6)&0x3F));putchar(0x80|(c&0x3F));}else{putchar(0xF0|(c>>18));putchar(0x80|((c>>12)&0x3F));putchar(0x80|((c>>6)&0x3F));putchar(0x80|(c&0x3F));}}
  return 0;}
static U64 MS co_clear(void*t){return 0;}
static U64 MS ci_read(void*t,U16*key){if(!avail){if(++polls==12){key[0]=0x17;key[1]=0;return 0;}return 0x8000000000000006ULL;} if(!script[sp])return 0x8000000000000006ULL;key[0]=0;key[1]=(U16)(unsigned char)script[sp++];if(key[1]=='\r')avail=0;return 0;}
int main(int argc,char**argv){
  setvbuf(stdout,0,_IONBF,0);model_path="toy.asmbin"; if(argc>1&&!strcmp(argv[1],"build")){build_model(model_path);return 0;}
  script=argc>1?argv[1]:"";
  static void* bs[0x30]; bs[0x28/8]=m_alloc;bs[0x60/8]=m_wait;bs[0x98/8]=m_handle;bs[0xF8/8]=m_stall;bs[0x100/8]=m_wd;
  sfs[1]=sfs_open; root[1]=f_open;root[2]=f_close;root[4]=f_read;root[7]=f_setpos; file[1]=f_open;file[2]=f_close;file[4]=f_read;file[7]=f_setpos;
  static void* cout[8]; cout[1]=co_out; cout[6]=co_clear; static void* cin[4]; cin[1]=ci_read; cin[2]=(void*)0x77;
  static void* st[16]; st[6]=cin; st[8]=cout; st[12]=bs;
  U64 r=efi_main((void*)0x1,st); printf("\nefi_main returned %llu; allocs=%d  pos=%u n_ids=%u gen_count=%u\n",(unsigned long long)r,allocs,pos,n_ids,gen_count);
  uint32_t*ids=(uint32_t*)(arena_base+0x10D000); printf("last prompt ids (%u):",n_ids);for(uint32_t i=0;i<n_ids;i++)printf(" %u",ids[i]);printf("\n");return 0;}
