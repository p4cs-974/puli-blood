#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
// usage: lut N ; times lut variants against the shipped tern_gemm_prefill on one 19968x6656 matrix and checks both against the CPU.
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
 void(^run)(NSString*,NSString*,NSString*,NSDictionary*,id<MTLBuffer>,id<MTLBuffer>,MTLSize,MTLSize)=^(NSString*lab,NSString*file,NSString*fn,NSDictionary*mac,id<MTLBuffer> xb,id<MTLBuffer> qb,MTLSize gr,MTLSize tg){
  NSError*e=nil;MTLCompileOptions*o=[MTLCompileOptions new];o.mathMode=MTLMathModeFast;o.preprocessorMacros=mac;
  id<MTLLibrary> l=[d newLibraryWithSource:[NSString stringWithContentsOfFile:file encoding:4 error:nil] options:o error:&e]; if(!l){printf("%s %s\n",lab.UTF8String,e.localizedDescription.UTF8String);return;}
  id<MTLComputePipelineState> ps=[d newComputePipelineStateWithFunction:[l newFunctionWithName:fn] error:&e]; if(!ps||ps.maxTotalThreadsPerThreadgroup<tg.width*tg.height){printf("%s: pipeline unusable (max threads %lu) %s\n",lab.UTF8String,ps.maxTotalThreadsPerThreadgroup,e.localizedDescription.UTF8String);return;}
  double T[5]; memset(y,0,(size_t)N*M*4);
  for(int i=0;i<5;i++){id<MTLCommandBuffer> cb=[cq commandBuffer];id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];[en setComputePipelineState:ps];
   id<MTLBuffer> bs[6]={xb,qb,g,s,r,Y};for(int b=0;b<6;b++)[en setBuffer:bs[b] offset:0 atIndex:b];uint32_t p[4]={N,M,K,0};[en setBytes:p length:16 atIndex:6];
   [en dispatchThreadgroups:gr threadsPerThreadgroup:tg];[en endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.error){printf("%s err %s\n",lab.UTF8String,cb.error.localizedDescription.UTF8String);return;}T[i]=cb.GPUEndTime-cb.GPUStartTime;}
  double err=0;for(int a=0;a<4;a++)for(int b=0;b<2;b++)err=fmax(err,fabs(y[(size_t)ct[b]*M+cr[a]]-ref[a][b]));
  for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)if(T[j]<T[i]){double t=T[i];T[i]=T[j];T[j]=t;}
  printf("%-34s med %7.2f ms [%6.2f-%6.2f]  %6.2f TFLOP-equiv  maxerr %.4f (ref %.2f)\n",lab.UTF8String,T[2]*1e3,T[0]*1e3,T[4]*1e3,2.0*N*M*K/T[2]/1e12,err,ref[1][1]);};
 run(@"shipped tern_gemm",@"../kernels/puli.metal",@"tern_gemm_prefill",@{},Xo,q2,MTLSizeMake((M+31)/32,(N+31)/32,1),MTLSizeMake(32,4,1));
 int V[][4]={{1,8,128,128},{1,8,256,128},{1,16,128,128},{1,8,256,192},{2,4,128,64},{2,8,128,64},{2,4,256,64},{2,8,256,64},{2,4,512,64}};
 for(int i=0;i<9;i++){int*v=V[i];if(ac>2&&atoi(av[2])!=i)continue;NSString*L=[NSString stringWithFormat:@"lut T=%d R=%d NT=%d KT=%d",v[0]*4,v[1],v[2],v[3]];
  run(L,@"lut.metal",@"lut",@{@"TV":@(v[0]),@"R":@(v[1]),@"NT":@(v[2]),@"KT":@(v[3])},X,q,MTLSizeMake((M+v[1]*v[2]-1)/(v[1]*v[2]),(N+v[0]*4-1)/(v[0]*4),1),MTLSizeMake(v[2],1,1));}
 run(@"shipped tern_gemm (again)",@"../kernels/puli.metal",@"tern_gemm_prefill",@{},Xo,q2,MTLSizeMake((M+31)/32,(N+31)/32,1),MTLSizeMake(32,4,1));
}}
