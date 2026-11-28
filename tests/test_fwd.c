// Native test: runs forward.asm (via ms_abi) on a synthetic 4-layer model and compares with a C reference.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <immintrin.h>
#include <sys/mman.h>
#define MS __attribute__((ms_abi))
extern uint32_t MS qwen35_forward_token(uint8_t* base, void* rt, uint32_t tok, uint32_t pos);
static uint64_t rs=88172645463325252ULL;
static float rnd(void){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (float)((rs>>11)*(1.0/9007199254740992.0));}
static float gauss(void){float u=rnd()+1e-9f,v=rnd();return sqrtf(-2*logf(u))*cosf(6.2831853f*v);}
static float h2f(uint16_t h){return _cvtsh_ss(h);} static uint16_t f2h(float f){return _cvtss_sh(f,0);}
static void qblock(const float*s,uint8_t*d){float am=0;for(int i=0;i<32;i++){float a=fabsf(s[i]);if(a>am)am=a;}
  uint16_t dh=f2h(am/127.f);float dd=h2f(dh),inv=dd>0?1.f/dd:0;memcpy(d,&dh,2);for(int i=0;i<32;i++){int q=(int)lrintf(s[i]*inv);if(q>127)q=127;if(q<-127)q=-127;d[2+i]=(uint8_t)(int8_t)q;}}
static void qrow(const float*x,uint8_t*o,int nb){for(int b=0;b<nb;b++)qblock(x+b*32,o+b*34);}
static void qmv(const uint8_t*W,int rows,int nb,const uint8_t*xq,float*y){
  for(int r=0;r<rows;r++){double s=0;for(int b=0;b<nb;b++){const uint8_t*w=W+((size_t)r*nb+b)*34,*x=xq+b*34;int acc=0;for(int i=0;i<32;i++)acc+=(int8_t)w[2+i]*(int8_t)x[2+i];uint16_t a,c;memcpy(&a,w,2);memcpy(&c,x,2);s+=(double)acc*h2f(a)*h2f(c);}y[r]=(float)s;}}
static float silu(float x){return x/(1+expf(-x));}
static void rms(float*o,const float*x,const float*w,int n){double ss=0;for(int i=0;i<n;i++)ss+=(double)x[i]*x[i];double inv=1/sqrt(ss/n+1e-6);for(int i=0;i<n;i++)o[i]=(float)(x[i]*inv*w[i]);}

#define L 4
#define V 600
#define HID 1024
#define FFN 3584
#define MAXPOS 8
static uint8_t* img; static size_t used=4096;
static size_t put(const void*p,size_t n){used=(used+63)&~63ULL;size_t o=used;memcpy(img+o,p,n);used+=n;return o;}
static uint8_t* qmat(float sigma,int rows,int nb,size_t*off){size_t n=(size_t)rows*nb*34;uint8_t*b=malloc(n);float t[32];
  for(int r=0;r<rows;r++)for(int k=0;k<nb;k++){for(int i=0;i<32;i++)t[i]=gauss()*sigma;qblock(t,b+((size_t)r*nb+k)*34);}
  *off=put(b,n);return b;}
static size_t fvec(int n,float mu,float sd,float**keep){float*f=malloc(n*4);for(int i=0;i<n;i++)f[i]=mu+sd*gauss();size_t o=put(f,n*4);if(keep)*keep=f;else free(f);return o;}

typedef struct{ // per-layer floats kept for the reference
  uint8_t *qkvz,*ba,*out,*gq,*gk,*gv,*go,*mg,*mu,*md; float *inw,*postw,*conv,*alog,*dtb,*normw,*qn,*kn; } Lay;

int main(void){
  img=aligned_alloc(64,1<<28);memset(img,0,1<<28);
  Lay ly[L]; uint64_t descoff[L][16]; memset(descoff,0,sizeof descoff);
  size_t eo; uint8_t*emb=qmat(0.5f,V,32,&eo);
  for(int l=0;l<L;l++){Lay*y=&ly[l];uint64_t*d=descoff[l];int gqa=(l==3);
    d[0]=fvec(HID,1,0.1f,&y->inw); d[1]=fvec(HID,1,0.1f,&y->postw);
    d[2]=({size_t o;y->mg=qmat(0.7f/32,FFN,32,&o);o;}); d[3]=({size_t o;y->mu=qmat(0.7f/32,FFN,32,&o);o;}); d[4]=({size_t o;y->md=qmat(0.5f/60,HID,112,&o);o;});
    if(gqa){ d[5]=({size_t o;y->gq=qmat(0.7f/32,4096,32,&o);o;}); d[6]=({size_t o;y->gk=qmat(0.7f/32,512,32,&o);o;}); d[7]=({size_t o;y->gv=qmat(0.7f/32,512,32,&o);o;});
      d[8]=({size_t o;y->go=qmat(0.5f/45,HID,64,&o);o;}); d[9]=fvec(256,1,0.1f,&y->qn); d[10]=fvec(256,1,0.1f,&y->kn);}
    else { d[5]=({size_t o;y->qkvz=qmat(0.7f/32,8192,32,&o);o;}); d[6]=({size_t o;y->ba=qmat(0.7f/32,32,32,&o);o;});
      d[7]=fvec(4*6144,0,0.35f,&y->conv); d[8]=fvec(16,-1.0f,0.7f,&y->alog); d[9]=fvec(16,-0.5f,1.0f,&y->dtb); d[10]=fvec(128,1,0.1f,&y->normw);
      d[11]=({size_t o;y->out=qmat(0.5f/45,HID,64,&o);o;}); }
  }
  size_t fn_off; float*fnw; fn_off=fvec(HID,1,0.1f,&fnw);
  used=(used+63)&~63ULL; size_t desc_off=used; for(int l=0;l<L;l++){put(descoff[l],128);} 
  uint32_t*h=(uint32_t*)img; h[0]=0x41353351;h[1]=1;h[5]=V;h[6]=HID;h[7]=FFN;h[8]=L;h[9]=0x8;
  *(uint64_t*)(img+0x78)=desc_off;*(uint64_t*)(img+0x80)=eo;*(uint64_t*)(img+0x88)=fn_off;
  // runtime
  void* rt[16]; memset(rt,0,sizeof rt);
  #define BUF(i,bytes) rt[i]=aligned_alloc(64,((bytes)+63)&~63ULL),memset(rt[i],0,((bytes)+63)&~63ULL)
  BUF(0,4096);BUF(1,4096);BUF(2,4096);BUF(3,4096);BUF(4,8192*4);BUF(5,256);BUF(6,256);BUF(7,256);BUF(8,2048*4);BUF(9,FFN*4);BUF(10,FFN*4);BUF(11,V*4);
  rt[12]=mmap(0,18u<<20,3,0x22,-1,0); rt[13]=mmap(0,18*73728,3,0x22,-1,0); rt[14]=mmap(0,6*(size_t)33554432,3,0x22,-1,0); rt[15]=0;
  // reference state
  float *S=calloc(3*16*128*128,4),*cst=calloc(3*3*6144,4),*kc=calloc(MAXPOS*512,4),*vc=calloc(MAXPOS*512,4);
  int toks[MAXPOS]={5,77,310,9,451,123,2,599}; double minc=1; double worst=0;
  for(int pos=0;pos<MAXPOS;pos++){
    int tk=toks[pos];
    // ---- reference ----
    float x[HID],xn[HID],att[HID]; uint8_t q8[3808];
    {const uint8_t*r=emb+(size_t)tk*32*34;for(int b=0;b<32;b++){uint16_t a;memcpy(&a,r+b*34,2);for(int i=0;i<32;i++)x[b*32+i]=h2f(a)*(int8_t)r[b*34+2+i];}}
    int dn=0;
    for(int l=0;l<L;l++){Lay*y=&ly[l];
      rms(xn,x,y->inw,HID);qrow(xn,q8,32);
      float mix[2048];
      if(l!=3){ float*qkvz=malloc(8192*4),ba[32];qmv(y->qkvz,8192,32,q8,qkvz);qmv(y->ba,32,32,q8,ba);
        float*cs=cst+dn*3*6144; float cv[6144];
        for(int c=0;c<6144;c++){float o=y->conv[c]*cs[c]+y->conv[6144+c]*cs[6144+c]+y->conv[2*6144+c]*cs[2*6144+c]+y->conv[3*6144+c]*qkvz[c];cv[c]=silu(o);
          cs[c]=cs[6144+c];cs[6144+c]=cs[2*6144+c];cs[2*6144+c]=qkvz[c];}
        for(int hh=0;hh<32;hh++){double ss=0;for(int i=0;i<128;i++)ss+=(double)cv[hh*128+i]*cv[hh*128+i];double sc=(hh<16?0.08838834764831845:1.0)/sqrt(ss+1e-6);for(int i=0;i<128;i++)cv[hh*128+i]*=sc;}
        for(int hh=0;hh<16;hh++){double b=1/(1+exp(-(double)ba[hh]));double u=ba[16+hh]+y->dtb[hh];double sp=u>20?u:log1p(exp(u));double g=exp(-exp((double)y->alog[hh])*sp);
          float*St=S+((size_t)dn*16+hh)*128*128;const float*q=cv+hh*128,*k=cv+2048+hh*128,*v=cv+4096+hh*128;float kv[128]={0},d[128];
          for(int a=0;a<128;a++)for(int c=0;c<128;c++){St[a*128+c]*=g;kv[c]+=St[a*128+c]*k[a];}
          for(int c=0;c<128;c++)d[c]=(v[c]-kv[c])*b; for(int a=0;a<128;a++)for(int c=0;c<128;c++)St[a*128+c]+=k[a]*d[c];
          float o[128];for(int c=0;c<128;c++){double s=0;for(int a=0;a<128;a++)s+=St[a*128+c]*q[a];o[c]=s;}
          float t[128];rms(t,o,y->normw,128);for(int c=0;c<128;c++)mix[hh*128+c]=t[c]*silu(qkvz[6144+hh*128+c]);}
        free(qkvz);dn++;
        qrow(mix,q8,64);qmv(y->out,HID,64,q8,att);
      } else {
        float qg[4096],k[512],v[512];qmv(y->gq,4096,32,q8,qg);qmv(y->gk,512,32,q8,k);qmv(y->gv,512,32,q8,v);
        float q[8][256],gt[8][256];
        for(int hh=0;hh<8;hh++){memcpy(q[hh],qg+hh*512,1024);memcpy(gt[hh],qg+hh*512+256,1024);rms(q[hh],q[hh],y->qn,256);
          for(int i=0;i<32;i++){double ang=pos*pow(1e7,-2.0*i/64.0);float c=cos(ang),s=sin(ang),x1=q[hh][i],x2=q[hh][i+32];q[hh][i]=x1*c-x2*s;q[hh][i+32]=x2*c+x1*s;}}
        for(int kh=0;kh<2;kh++){rms(k+kh*256,k+kh*256,y->kn,256);for(int i=0;i<32;i++){double ang=pos*pow(1e7,-2.0*i/64.0);float c=cos(ang),s=sin(ang),x1=k[kh*256+i],x2=k[kh*256+i+32];k[kh*256+i]=x1*c-x2*s;k[kh*256+i+32]=x2*c+x1*s;}}
        memcpy(kc+pos*512,k,2048);memcpy(vc+pos*512,v,2048);
        for(int hh=0;hh<8;hh++){int kh=hh/4;double sc[MAXPOS],mx=-1e30,sum=0;for(int j=0;j<=pos;j++){double dd=0;for(int i=0;i<256;i++)dd+=q[hh][i]*kc[j*512+kh*256+i];sc[j]=dd*0.0625;if(sc[j]>mx)mx=sc[j];}
          for(int j=0;j<=pos;j++){sc[j]=exp(sc[j]-mx);sum+=sc[j];}
          for(int i=0;i<256;i++){double a=0;for(int j=0;j<=pos;j++)a+=sc[j]/sum*vc[j*512+kh*256+i];mix[hh*256+i]=a/(1+exp(-(double)gt[hh][i]));}}
        qrow(mix,q8,64);qmv(y->go,HID,64,q8,att);
      }
      for(int i=0;i<HID;i++)x[i]+=att[i];
      rms(xn,x,y->postw,HID);qrow(xn,q8,32);
      float*g=malloc(FFN*4),*u=malloc(FFN*4);qmv(y->mg,FFN,32,q8,g);qmv(y->mu,FFN,32,q8,u);for(int i=0;i<FFN;i++)g[i]=silu(g[i])*u[i];
      qrow(g,q8,112);qmv(y->md,HID,112,q8,att);for(int i=0;i<HID;i++)x[i]+=att[i];free(g);free(u);
    }
    rms(xn,x,fnw,HID);qrow(xn,q8,32);float*lg=malloc(V*4);qmv(emb,V,32,q8,lg);
    // ---- assembly ----
    ((uint64_t*)rt)[15]=1; uint32_t am=qwen35_forward_token(img,rt,tk,pos);
    float*al=rt[11];double dot=0,na=0,nb=0,mx=0,ml=0;int rm=0;for(int i=0;i<V;i++){dot+=(double)al[i]*lg[i];na+=(double)al[i]*al[i];nb+=(double)lg[i]*lg[i];double e=fabs(al[i]-lg[i]);if(e>mx)mx=e;if(fabs(lg[i])>ml)ml=fabs(lg[i]);if(lg[i]>lg[rm])rm=i;}
    double cs=dot/sqrt(na*nb);if(cs<minc)minc=cs;if(mx/ml>worst)worst=mx/ml;
    printf("pos %d tok %3d: logits cos %.7f  max|d|/max|ref| %.2e  argmax asm=%u ref=%d %s\n",pos,tk,cs,mx/ml,am,rm,am==(uint32_t)rm?"":"  <-- differs");
    free(lg);
  }
  printf("%s  worst cosine %.7f, worst rel err %.2e\n",(minc>0.9999&&worst<5e-3)?"PASS":"FAIL",minc,worst);
  // need_logits=0 path
  ((uint64_t*)rt)[15]=0; ((float*)rt[11])[0]=12345.f; uint32_t r0=qwen35_forward_token(img,rt,5,MAXPOS-1); printf("%s  need_logits=0 skips LM head (ret %u, logits untouched=%d)\n",(r0==0&&((float*)rt[11])[0]==12345.f)?"PASS":"FAIL",r0,((float*)rt[11])[0]==12345.f);
  return 0;}
