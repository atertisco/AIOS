#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <immintrin.h>
#include <unistd.h>
#include <alloca.h>
#include <sys/wait.h>
#define MS __attribute__((ms_abi))
extern void MS quantize_row_q8_0_avx2(const float*, uint8_t*, uint64_t);
extern void MS matvec_q8_0_avx2(const uint8_t*, const uint8_t*, float*, uint64_t, uint64_t);
extern void MS deltanet_step_head_avx2(float*, const float*, const float*, const float*, float*, float, float);
extern void MS vec_add_avx2(float*, const float*, uint32_t);
extern void MS dequant_row_q8_0_avx2(const uint8_t*, float*, uint32_t);
extern void MS rmsnorm_avx2(float*, const float*, const float*, uint32_t);
extern void MS swiglu_avx2(float*, const float*, uint32_t);
extern uint32_t MS argmax_f32_avx2(const float*, uint32_t);
extern void MS deltanet_conv_and_gates(void*, void*, void*, uint64_t);
extern void MS deltanet_gated_norm(float*, const float*, const float*);
extern void MS gqa_attention_step(void*, void*, void*, uint64_t, uint32_t);

static uint64_t rs = 88172645463325252ULL;
static float rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (float)((rs>>11)*(1.0/9007199254740992.0)); }
static float gauss(void){ float u=rnd()+1e-9f, v=rnd(); return sqrtf(-2*logf(u))*cosf(6.2831853f*v); }
static void* A(size_t n){ n=(n+63)&~63ULL; void*p=aligned_alloc(64,n); memset(p,0,n); return p; }
static int fails=0;
static void report(const char*name,double err,double tol){ int ok=err<=tol; if(!ok)fails++; printf("%s  %-34s max err %.3e (tol %.1e)\n",ok?"PASS":"FAIL",name,err,tol); }
static float h2f(uint16_t h){ return _cvtsh_ss(h); }
static uint16_t f2h(float f){ return _cvtss_sh(f,0); }

/* reference Q8 block quantization: FP16-rounded scale, ties-to-even, clamp +-127 (matches q35pack) */
static void qblock(const float*s,uint8_t*dst){
  float amax=0; for(int i=0;i<32;i++){ float a=fabsf(s[i]); if(a>amax)amax=a; }
  uint16_t dh=f2h(amax/127.f); float d=h2f(dh); float inv=d>0?1.f/d:0.f;
  memcpy(dst,&dh,2);
  for(int i=0;i<32;i++){ int q=(int)lrintf(s[i]*inv); if(q>127)q=127; if(q<-127)q=-127; dst[2+i]=(uint8_t)(int8_t)q; }
}

static void t_quant(void){
  int nb=64; float*x=A(nb*32*4); uint8_t*o=A(nb*34),*r=A(nb*34);
  for(int i=0;i<nb*32;i++) x[i]=gauss()*(i%97==0?8.f:0.7f);
  quantize_row_q8_0_avx2(x,o,nb);
  int sd=0,qd=0,qd2=0; for(int b=0;b<nb;b++){ qblock(x+b*32,r+b*34);
    if(memcmp(o+b*34,r+b*34,2))sd++;
    for(int i=0;i<32;i++){ int dq=abs((int8_t)o[b*34+2+i]-(int8_t)r[b*34+2+i]); if(dq)qd++; if(dq>1)qd2++; } }
  printf("INFO  quantize: scale mismatches %d/%d blocks, int8 mismatches %d/%d (off by >1: %d)\n",sd,nb,qd,nb*32,qd2);
  report("quantize_row_q8_0 (|dq|<=1)",qd2,0);
}
static void t_matvec(void){
  int rows=37,nb=32,cols=nb*32; float*W=A(rows*cols*4),*x=A(cols*4),*y=A(rows*4); uint8_t*Wq=A(rows*nb*34),*xq=A(nb*34);
  for(int i=0;i<rows*cols;i++)W[i]=gauss()*0.05f; for(int i=0;i<cols;i++)x[i]=gauss();
  for(int r=0;r<rows;r++)for(int b=0;b<nb;b++)qblock(W+r*cols+b*32,Wq+(r*nb+b)*34);
  for(int b=0;b<nb;b++)qblock(x+b*32,xq+b*34);
  matvec_q8_0_avx2(Wq,xq,y,rows,nb);
  double me=0,mx=0; for(int r=0;r<rows;r++){ double s=0; for(int b=0;b<nb;b++){ const uint8_t*w=Wq+(r*nb+b)*34,*xx=xq+b*34; int acc=0; for(int i=0;i<32;i++)acc+=(int8_t)w[2+i]*(int8_t)xx[2+i];
      uint16_t a,c; memcpy(&a,w,2); memcpy(&c,xx,2); s+=(double)acc*h2f(a)*h2f(c);} double e=fabs(s-y[r]); if(e>me)me=e; if(fabs(s)>mx)mx=fabs(s);} 
  report("matvec_q8_0 (rel to max|y|)",me/mx,2e-6);
  /* edge: rows=1, n_blocks=1 */
  matvec_q8_0_avx2(Wq,xq,y,1,1); { const uint8_t*w=Wq,*xx=xq; int acc=0; for(int i=0;i<32;i++)acc+=(int8_t)w[2+i]*(int8_t)xx[2+i]; uint16_t a,c; memcpy(&a,w,2); memcpy(&c,xx,2); double s=(double)acc*h2f(a)*h2f(c); report("matvec_q8_0 rows=1 nb=1",fabs(s-y[0])/(fabs(s)+1e-9),1e-5);} 
}
static void t_delta(void){
  float*S=A(128*128*4),*S2=A(128*128*4),*q=A(512),*k=A(512),*v=A(512),*o=A(512),*o2=A(512);
  for(int i=0;i<128*128;i++)S[i]=S2[i]=gauss()*0.1f; for(int i=0;i<128;i++){q[i]=gauss()*0.1f;k[i]=gauss()*0.09f;v[i]=gauss();}
  float g=0.93f,beta=0.37f;
  deltanet_step_head_avx2(S,q,k,v,o,g,beta);
  float kv[128]={0},d[128]; for(int kd=0;kd<128;kd++)for(int vd=0;vd<128;vd++){ S2[kd*128+vd]*=g; kv[vd]+=S2[kd*128+vd]*k[kd]; }
  for(int vd=0;vd<128;vd++)d[vd]=(v[vd]-kv[vd])*beta;
  for(int kd=0;kd<128;kd++)for(int vd=0;vd<128;vd++)S2[kd*128+vd]+=k[kd]*d[vd];
  for(int vd=0;vd<128;vd++){ double s=0; for(int kd=0;kd<128;kd++)s+=S2[kd*128+vd]*q[kd]; o2[vd]=s; }
  double es=0,eo=0; for(int i=0;i<128*128;i++)es=fmax(es,fabs(S[i]-S2[i])); for(int i=0;i<128;i++)eo=fmax(eo,fabs(o[i]-o2[i]));
  report("deltanet_step: state S",es,1e-5); report("deltanet_step: output o",eo,1e-5);
}
static void t_elem(void){
  int n=1024; float*a=A(n*4),*b=A(n*4),*r=A(n*4),*w=A(n*4),*out=A(n*4);
  for(int i=0;i<n;i++){a[i]=gauss();b[i]=gauss();w[i]=1+0.2f*gauss();}
  memcpy(r,a,n*4); vec_add_avx2(a,b,n); double e=0; for(int i=0;i<n;i++)e=fmax(e,fabs(a[i]-(r[i]+b[i]))); report("vec_add",e,0);
  uint8_t*q=A(32*34); for(int bb=0;bb<32;bb++)qblock(r+bb*32,q+bb*34); dequant_row_q8_0_avx2(q,out,32);
  e=0; for(int bb=0;bb<32;bb++){ uint16_t h; memcpy(&h,q+bb*34,2); for(int i=0;i<32;i++)e=fmax(e,fabs(out[bb*32+i]-h2f(h)*(int8_t)q[bb*34+2+i])); } report("dequant_row_q8_0",e,0);
  for(int i=0;i<n;i++)r[i]=gauss()*3; rmsnorm_avx2(out,r,w,n); double ss=0; for(int i=0;i<n;i++)ss+=(double)r[i]*r[i]; double inv=1/sqrt(ss/n+1e-6);
  e=0; for(int i=0;i<n;i++)e=fmax(e,fabs(out[i]-r[i]*inv*w[i])); report("rmsnorm (n=1024)",e,2e-5);
  rmsnorm_avx2(r,r,w,n); e=0; for(int i=0;i<n;i++)e=fmax(e,fabs(r[i]-out[i])); report("rmsnorm in-place",e,0);
  /* swiglu over a wide range, relative error */
  float*g=A(n*4),*u=A(n*4),*g0=A(n*4); for(int i=0;i<n;i++){ g0[i]=g[i]=(i%64)*(i&1?-1.3f:1.3f)*0.99f; u[i]=gauss(); } /* |g| up to ~82 */
  swiglu_avx2(g,u,n); double mr=0; for(int i=0;i<n;i++){ double x=g0[i]; double ref=x/(1+exp(-x))*u[i]; double d=fabs(g[i]-ref)/(fabs(ref)+1e-30); if(fabs(ref)>1e-20&&d>mr)mr=d; } report("swiglu rel err (|g|<=82)",mr,1e-5);
  float*x=A(1000*4); for(int i=0;i<1000;i++)x[i]=gauss(); x[777]=50; x[3]=50; x[999]=60;
  report("argmax n=1000 (tail)",argmax_f32_avx2(x,1000)!=999,0);
  x[999]=1; report("argmax first-of-ties",argmax_f32_avx2(x,1000)!=3,0);
  report("argmax n=5",argmax_f32_avx2(x+774,5)!=3,0);
}
static float silu(float x){return x/(1+expf(-x));}
static void rms_ref(float*o,const float*x,const float*w,int n){ double ss=0; for(int i=0;i<n;i++)ss+=(double)x[i]*x[i]; double inv=1/sqrt(ss/n+1e-6); for(int i=0;i<n;i++)o[i]=x[i]*inv*w[i]; }
static void t_gnorm(void){
  float*o=A(2048*4),*o2=A(2048*4),*z=A(2048*4),*w=A(128*4); for(int i=0;i<2048;i++){o[i]=o2[i]=gauss();z[i]=gauss()*2;} for(int i=0;i<128;i++)w[i]=0.9f+0.2f*rnd();
  deltanet_gated_norm(o,z,w); double e=0; for(int h=0;h<16;h++){ float t[128]; rms_ref(t,o2+h*128,w,128); for(int i=0;i<128;i++)e=fmax(e,fabs(o[h*128+i]-t[i]*silu(z[h*128+i]))); }
  report("deltanet_gated_norm",e,2e-5);
}
/* RuntimeState: array of 8-byte pointers indexed by offset/8 */
enum {RT_QKVZ=0x20,RT_BA=0x28,RT_G=0x30,RT_BETA=0x38,RT_MIXO=0x40,RT_DNCONV=0x68,RT_KV=0x70};
static void t_conv(void){
  uint8_t*arena=A(1<<20); uint64_t offW=4096, offA=4096+4*6144*4, offDt=offA+256; float*Wc=(float*)(arena+offW),*Al=(float*)(arena+offA),*Dt=(float*)(arena+offDt);
  for(int i=0;i<4*6144;i++)Wc[i]=gauss()*0.5f; for(int i=0;i<16;i++){Al[i]=-1.5f+gauss();Dt[i]=-1.5f+2*gauss();}
  void*rt[32]={0}; float*qkvz=A(8192*4),*ba=A(32*4),*gd=A(16*4),*bt=A(16*4); uint8_t*cs=A(3*73728); float*cs_ref=A(73728);
  rt[RT_QKVZ/8]=qkvz; rt[RT_BA/8]=ba; rt[RT_G/8]=gd; rt[RT_BETA/8]=bt; rt[RT_DNCONV/8]=cs;
  uint64_t desc[16]={0}; desc[0x38/8]=offW; desc[0x40/8]=offA; desc[0x48/8]=offDt;
  /* dn_idx=2 -> state offset 2*73728; reference state layout [3][6144], frame 0 = oldest */
  double eq=0,eg=0,eb=0; float*in=A(6144*4),*exp_=A(6144*4);
  for(int step=0;step<6;step++){
    for(int i=0;i<6144;i++){ in[i]=gauss(); qkvz[i]=in[i]; } for(int i=0;i<32;i++)ba[i]=gauss()*2;
    deltanet_conv_and_gates(arena,rt,desc,0);   /* idx 0 */
    /* reference */
    for(int c=0;c<6144;c++){ float s0=cs_ref[c],s1=cs_ref[6144+c],s2=cs_ref[2*6144+c],cur=in[c];
      float o=Wc[c]*s0+Wc[6144+c]*s1+Wc[2*6144+c]*s2+Wc[3*6144+c]*cur; exp_[c]=silu(o); cs_ref[c]=s1;cs_ref[6144+c]=s2;cs_ref[2*6144+c]=cur; }
    for(int h=0;h<32;h++){ double ss=0; for(int i=0;i<128;i++)ss+=(double)exp_[h*128+i]*exp_[h*128+i]; double sc=(h<16?0.08838834764831845:1.0)/sqrt(ss+1e-6); for(int i=0;i<128;i++)exp_[h*128+i]*=sc; }
    for(int i=0;i<4096;i++){ double rel=fabs(qkvz[i]-exp_[i])/(fabs(exp_[i])+1e-3); if(rel>eq)eq=rel; }
    for(int i=4096;i<6144;i++){ double rel=fabs(qkvz[i]-exp_[i])/(fabs(exp_[i])+1e-3); if(rel>eq)eq=rel; }
    for(int h=0;h<16;h++){ double b=1/(1+exp(-(double)ba[h])); double u=ba[16+h]+Dt[h]; double sp=u>20?u:log1p(exp(u)); double g=exp(-exp((double)Al[h])*sp);
      eb=fmax(eb,fabs(bt[h]-b)); eg=fmax(eg,fabs(gd[h]-g)/(g+1e-9)); }
  }
  report("conv1d+SiLU+L2 (rel, 6 steps)",eq,1e-4); report("beta=sigmoid(b)",eb,1e-6); report("decay g (rel err)",eg,1e-3);
  printf("INFO  decay g relative error %.3e\n",eg);
  /* dn_idx indexing: state for idx 2 must land at +2*73728 */
  deltanet_conv_and_gates(arena,rt,desc,2); int nz=0; for(int i=0;i<24576;i++) if(((float*)(cs+2*73728))[6144*2+i%6144]!=0){nz=1;break;}
  report("conv state indexing (dn_idx=2)",nz?0:1,0);
}
static void rope_ref(float*a,int pos){ for(int i=0;i<32;i++){ double ang=pos*pow(1e7,-2.0*i/64.0); float c=cos(ang),s=sin(ang); float x1=a[i],x2=a[i+32]; a[i]=x1*c-x2*s; a[i+32]=x2*c+x1*s; } }
static int gqa_run(int shift){
  void*pad=alloca(shift?16:0); (void)pad;
  uint8_t*arena=A(1<<16); uint64_t offQ=1024,offK=offQ+256*4*2; float*qn=(float*)(arena+offQ),*kn=(float*)(arena+offK);
  for(int i=0;i<256;i++){qn[i]=0.3f*rnd();kn[i]=0.5f*rnd();}
  size_t layer=33554432ULL; uint8_t*kv=A(2*layer); void*rt[32]={0}; float*qkvz=A(8192*4),*mixo=A(2048*4);
  rt[RT_QKVZ/8]=qkvz; rt[RT_MIXO/8]=mixo; rt[RT_KV/8]=kv; uint64_t desc[16]={0}; desc[0x48/8]=offQ; desc[0x50/8]=offK;
  int T=24; float*kc=A(T*512*4),*vc=A(T*512*4); double eo=0;
  for(int pos=0;pos<T;pos++){
    for(int i=0;i<4096;i++)qkvz[i]=gauss(); for(int i=0;i<1024;i++)qkvz[4096+i]=gauss();
    float qg[4096],k[512],v[512]; memcpy(qg,qkvz,4096*4); memcpy(k,qkvz+4096,512*4); memcpy(v,qkvz+4608,512*4);
    gqa_attention_step(arena,rt,desc,1,pos);   /* gqa layer idx 1 */
    float q[8][256],gate[8][256]; for(int h=0;h<8;h++){ memcpy(q[h],qg+h*512,1024); memcpy(gate[h],qg+h*512+256,1024); rms_ref(q[h],q[h],qn,256); rope_ref(q[h],pos); }
    for(int kh=0;kh<2;kh++){ rms_ref(k+kh*256,k+kh*256,kn,256); rope_ref(k+kh*256,pos); }
    memcpy(kc+pos*512,k,2048); memcpy(vc+pos*512,v,2048);
    for(int h=0;h<8;h++){ int kh=h/4; double sc[64],mx=-1e30,sum=0; for(int j=0;j<=pos;j++){ double d=0; for(int i=0;i<256;i++)d+=q[h][i]*kc[j*512+kh*256+i]; sc[j]=d*0.0625; if(sc[j]>mx)mx=sc[j]; }
      for(int j=0;j<=pos;j++){ sc[j]=exp(sc[j]-mx); sum+=sc[j]; }
      for(int i=0;i<256;i++){ double a=0; for(int j=0;j<=pos;j++)a+=sc[j]/sum*vc[j*512+kh*256+i]; a*=1/(1+exp(-(double)gate[h][i])); eo=fmax(eo,fabs(a-mixo[h*256+i])); } }
  }
  printf("%s  gqa_attention_step (rsp shift %d)         max err %.3e (tol 5.0e-05)\n",eo<5e-5?"PASS":"FAIL",shift,eo); return eo<5e-5?0:1;
}
static void t_gqa(void){
  for(int shift=0;shift<2;shift++){ fflush(stdout); pid_t p=fork(); if(p==0){ int rc=gqa_run(shift); fflush(stdout); _exit(rc); } int st; waitpid(p,&st,0);
    if(WIFSIGNALED(st)){ printf("FAIL  gqa_attention_step (rsp shift %d) crashed with signal %d\n",shift,WTERMSIG(st)); fails++; } else if(WEXITSTATUS(st)) fails++; }
}
int main(int c,char**v){ if(c>1){ return gqa_run(0);} t_quant(); t_matvec(); t_delta(); t_elem(); t_gnorm(); t_conv(); t_gqa(); printf(fails?"\n%d FAILED\n":"\nALL PASSED\n",fails); return fails?1:0; }
