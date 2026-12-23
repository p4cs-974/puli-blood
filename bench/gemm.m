#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
// usage: lut N ; times lut variants against the shipped tern_gemm_prefill on one 19968x6656 matrix and checks both against the CPU.
int cmp(const void*,const void*);
int main(int ac,char**av){@autoreleasepool{
 uint32_t N=ac>1?atoi(av[1]):64,M=19968,K=6656; id<MTLDevice> d=MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> cq=[d newCommandQueue];
 id<MTLBuffer>(^nb)(size_t)=^(size_t n){return [d newBufferWithLength:n options:0];};
 id<MTLBuffer> X=nb(N*K*2),Xo=nb(N*K*2),q=nb((size_t)M*K/4),q2=nb((size_t)M*K/4),g=nb(M*K/64),s=nb(M*K/64),r=nb(M*4),Y=nb((size_t)N*M*4);
 __fp16*x=X.contents,*xo=Xo.contents; uint32_t*Q=q.contents,*O=q2.contents; uint8_t*gp=g.contents; __fp16*sp=s.contents; float*rp=r.contents,*y=Y.contents;
 srandom(1); for(size_t i=0;i<(size_t)N*K;i++)x[i]=(random()%2001-1000)/700.0f;
 for(size_t t=0;t<N;t++)for(uint32_t b=0;b<K;b+=16)for(int j=0;j<16;j++)xo[t*K+b+2*(j&7)+(j>>3)]=x[t*K+b+j];
 int p3[4]={27,9,3,1};
 for(size_t i=0;i<(size_t)M*K/16;i++){uint32_t c=0,o=0;for(int j=0;j<16;j++){int t=random()%3;c+=(uint32_t)(t*p3[j&3])<<(8*(j/4));uint32_t bits=t==0?3:t==2?1:0;o|=bits<<((j>=8?30:14)-2*(j&7));}Q[i]=c;O[i]=o;}
 for(size_t i=0;i<M*K/64;i++)gp[i]=random(); for(size_t i=0;i<M*K/128;i++)sp[i]=.02f+(random()%100)/5000.f; for(uint32_t i=0;i<M;i++)rp[i]=1+(random()%100)/300.f;
 float G[4]={.62,.86,1.12,1.48}; static uint32_t cr[4]; uint32_t cr_[4]={0,777,12345,M-1}; static double ref[4][2]; static uint32_t ct[2]; memcpy(cr,cr_,16); ct[1]=N-1;
 for(int a=0;a<4;a++)for(int b=0;b<2;b++){double S=0;size_t R=cr[a];for(uint32_t k=0;k<K;k++){uint32_t w=Q[R*(K/16)+k/16]>>(8*((k%16)/4))&255;int t=(w/p3[k&3])%3-1;uint32_t c=k/16;S+=t*(double)x[(size_t)ct[b]*K+k]*G[gp[R*(K/64)+c/4]>>(2*(c&3))&3]*sp[R*(K/128)+c/8];}ref[a][b]=S*rp[R];}

 #define MAXV 32
 static id<MTLComputePipelineState> PS[MAXV]; static id<MTLBuffer> XB[MAXV],QB[MAXV]; static MTLSize GR[MAXV],TG[MAXV]; static char NM[MAXV][64]; static double T[MAXV][64]; int nv=0;

 int V[][8]={{0},{4,4,2,2,32,8,0},{32,32,64,1,-1},{32,32,64,2,-1},{32,32,64,4,-1},{32,32,32,4,-1},{32,32,128,4,-1},{64,32,32,1,-1},{64,32,64,4,-1},{64,32,32,4,-1},{32,64,32,4,-1},{16,32,64,4,-1},{16,64,64,4,-1}};
 int V4[][8]={{0},{8,32,64,1,-1},{4,1,0,4,-2},{4,2,0,1,-2},{4,2,0,2,-2},{4,2,0,4,-2},{4,4,0,1,-2},{4,4,0,2,-2},{4,4,0,4,-2},{4,8,0,2,-2}};
 if(N<=8){memset(V,0,sizeof V);memcpy(V,V4,sizeof V4);for(int i=1;i<10;i++)if(V[i][0]<(int)N)V[i][0]=N;}
 int total=N<=8?10:sizeof V/sizeof*V, rounds=ac>2?atoi(av[2]):9;
 for(int i=0;i<total;i++){int*v=V[i];NSString*file=@"../kernels/puli.metal",*fn=@"tern_gemm_prefill";NSDictionary*mac=@{};int tm=32,tn=32,sg=4;snprintf(NM[nv],64,"shipped");BOOL mpp=v[4]==-1,dotk=v[4]==-2;
  if(dotk){file=@"dot.metal";fn=@"gemm";tm=v[0];tn=v[1]*v[3];sg=v[3];mac=@{@"TM":@(v[0]),@"TN":@(v[1]),@"SG":@(v[3])};snprintf(NM[nv],64,"dot W%d rows%d sg%d",v[0],v[1],v[3]);}
  else if(mpp){file=@"mpp.metal";fn=@"gemm";tm=v[0]*v[3];tn=v[1];sg=v[3];mac=@{@"TM":@(v[0]),@"TN":@(v[1]),@"KC":@(v[2]),@"SG":@(v[3])};snprintf(NM[nv],64,"mpp tm%d tn%d kc%d sg%d",v[0],v[1],v[2],v[3]);}
  else if(v[0]){tm=v[0]*8*v[2];tn=v[1]*8*v[3];sg=v[2]*v[3];file=@"gemm.metal";fn=@"gemm";
   mac=@{@"GM":@(v[0]),@"GN":@(v[1]),@"SM":@(v[2]),@"SN":@(v[3]),@"BK":@(v[4]),@"PAD":@(v[5]),@"ACC":@"float"};snprintf(NM[nv],64,"gm%dxgn%d sg%dx%d bk%d pad%d",v[0],v[1],v[2],v[3],v[4],v[5]);}
  NSError*e=nil;MTLCompileOptions*o=[MTLCompileOptions new];o.mathMode=MTLMathModeFast;o.preprocessorMacros=mac;XB[nv]=mpp?X:Xo;if(mpp)o.languageVersion=MTLLanguageVersion4_0;
  id<MTLLibrary> l=[d newLibraryWithSource:[NSString stringWithContentsOfFile:file encoding:4 error:nil] options:o error:&e];if(!l){printf("%s\n",[e.localizedDescription substringToIndex:MIN(300,e.localizedDescription.length)].UTF8String);continue;}
  id<MTLComputePipelineState> ps=[d newComputePipelineStateWithFunction:[l newFunctionWithName:fn] error:&e];if(!ps||ps.maxTotalThreadsPerThreadgroup<32*sg){printf("%s unusable\n",NM[nv]);continue;}
  PS[nv]=ps;GR[nv]=MTLSizeMake((M+tn-1)/tn,(N+tm-1)/tm,1);TG[nv]=MTLSizeMake(32,sg,1);nv++;}
 double err=0;
 for(int R=-1;R<rounds;R++)for(int j=0;j<nv;j++){int i=(j+R+nv)%nv;id<MTLCommandBuffer> cb=[cq commandBuffer];id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];[en setComputePipelineState:PS[i]];
   id<MTLBuffer> bs[6]={XB[i],q2,g,s,r,Y};for(int b=0;b<6;b++)[en setBuffer:bs[b] offset:0 atIndex:b];uint32_t p[4]={N,M,K,0};[en setBytes:p length:16 atIndex:6];
   [en dispatchThreadgroups:GR[i] threadsPerThreadgroup:TG[i]];[en endEncoding];if(R<0)memset(y,0,(size_t)N*M*4);[cb commit];[cb waitUntilCompleted];if(cb.error)printf("%s err\n",NM[i]);
   if(R>=0)T[i][R]=cb.GPUEndTime-cb.GPUStartTime;else for(int a=0;a<4;a++)for(int b=0;b<2;b++){double e=fabs(y[(size_t)ct[b]*M+cr[a]]-ref[a][b]);err=fmax(err,e);if(e>.01)printf("%s WRONG %g\n",NM[i],e);}}
 printf("N=%u rounds=%d worst error vs CPU %.4f\n",N,rounds,err);
 for(int i=0;i<nv;i++){double a[64],b[64];for(int R=0;R<rounds;R++){a[R]=T[i][R];b[R]=T[0][R]/T[i][R];}qsort(a,rounds,8,cmp);qsort(b,rounds,8,cmp);
  printf("%-30s med %6.2f ms [%6.2f-%6.2f] %5.2f TFLOPS  speedup vs shipped %.2fx [%.2f-%.2f]\n",NM[i],a[rounds/2]*1e3,a[0]*1e3,a[rounds-1]*1e3,2.0*N*M*K/a[rounds/2]/1e12,b[rounds/2],b[0],b[rounds-1]);}
}return 0;}
int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
