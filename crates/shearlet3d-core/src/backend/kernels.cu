// SPDX-License-Identifier: MIT OR Apache-2.0
// Original kernels implementing the published pyramid equations and ordinary
// linear convolution. REAL and REAL_BITS are supplied by the NVRTC caller.
typedef unsigned long long U;
struct C { REAL x, y; };
__device__ C add(C a,C b){return {a.x+b.x,a.y+b.y};}
__device__ C scale(C a,REAL b){return {a.x*b,a.y*b};}
__device__ U tid(){return (U)blockIdx.x*blockDim.x+threadIdx.x;}
__device__ U step(){return (U)blockDim.x*gridDim.x;}
extern "C" __global__ void fill(REAL* a,U n,double value){for(U i=tid();i<n;i+=step())a[i]=(REAL)value;}
extern "C" __global__ void axpby(const REAL* a,const REAL* b,REAL* c,U n,double alpha,double beta){for(U i=tid();i<n;i+=step())c[i]=(REAL)alpha*a[i]+(REAL)beta*b[i];}
extern "C" __global__ void threshold(REAL* a,U n,double t){for(U i=tid();i<n;i+=step())if(fabs(a[i])<=(REAL)t)a[i]=0;}
extern "C" __global__ void normalize(REAL* a,U n,double v){for(U i=tid();i<n;i+=step())a[i]*=(REAL)v;}
extern "C" __global__ void multiply(const C* a,const C* b,C* c,U n){for(U i=tid();i<n;i+=step()){C x=a[i],y=b[i];c[i]={x.x*y.x-x.y*y.y,x.x*y.y+x.y*y.x};}}
// C-order coordinate transforms. Shape descriptors have no fixed rank limit.
extern "C" __global__ void pad_crop(const REAL* a,REAL* b,U count,const U* src,const U* dst,U rank,U lanes,U terminal){
 for(U i=tid();i<count;i+=step()){U q=i,si=0,s=1;for(U d=rank;d-->0;){U k=q%dst[d];q/=dst[d];if(terminal&&k>=src[d])k=src[d]-1;si+=k*s;s*=src[d];}for(U j=0;j<lanes;j++)b[i*lanes+j]=a[si*lanes+j];}
}
extern "C" __global__ void axis_gather(const C* a,C* b,U n,U len,U stride,U reverse){
 for(U i=tid();i<n;i+=step()){U k=i%len,lane=i/len;U j=(lane/stride)*len*stride+k*stride+lane%stride;if(reverse)b[j]=a[i];else b[i]=a[j];}
}
extern "C" __global__ void expand_full(const C* a,C* b,U n,const U* shape,U rank){
 U last=shape[rank-1],packed=last/2+1;for(U i=tid();i<n;i+=step()){U k=i%last;if(k<packed)b[i]=a[(i/last)*packed+k];else{U q=i,j=0,s=1;for(U d=rank;d-->0;){U x=q%shape[d];q/=shape[d];x=x?shape[d]-x:0;j+=x*s;s*=d==rank-1?packed:shape[d];}C z=a[j];b[i]={z.x,-z.y};}}
}
// All pyramid spectra are last-axis packed. Zero-weight coincident Nyquist
// destinations are skipped; constructor checks injectivity of nonzero factors.
__device__ REAL low_factor(U i,const U* shape,const U* out,const U* offsets,const double* factors,U rank,U* mapped){
 U q=i,j=0,s=1;REAL l=1;for(U d=rank;d-->0;){U n=shape[d],size=d==rank-1?n/2+1:n,k=q%size;q/=size;long long f=(d!=rank-1&&k>n/2)?(long long)k-(long long)n:(long long)k;U af=f<0?(U)(-f):(U)f;U len=offsets[d+1]-offsets[d];if(af>=len){l=0;}else l*=(REAL)factors[offsets[d]+af];long long m=f<0?(long long)out[d]+f:f;U os=d==rank-1?out[d]/2+1:out[d];if(m<0||(U)m>=os)l=0;else j+=(U)m*s;s*=os;}*mapped=j;return l;
}
extern "C" __global__ void pyramid_split(const C* x,C* hi,C* lo,U n,const U* shape,const U* out,const U* offsets,const double* factors,U rank,double dscale){
 for(U i=tid();i<n;i+=step()){U j;REAL l=low_factor(i,shape,out,offsets,factors,rank,&j);REAL h=sqrt(fmax((REAL)0,(REAL)1-l*l));hi[i]=scale(x[i],h);if(l!=(REAL)0)lo[j]=scale(x[i],l*(REAL)dscale);}
}
extern "C" __global__ void pyramid_join(const C* hi,const C* lo,C* x,U n,const U* shape,const U* out,const U* offsets,const double* factors,U rank,double dscale){
 for(U i=tid();i<n;i+=step()){U j;REAL l=low_factor(i,shape,out,offsets,factors,rank,&j);REAL h=sqrt(fmax((REAL)0,(REAL)1-l*l));C z=scale(hi[i],h);if(l!=(REAL)0)z=add(z,scale(lo[j],l*(REAL)dscale));x[i]=z;}
}
// Overlap-save gathers zero-extended input at global output coordinates.
// desc stores [input_shape,kernel_shape,fft_shape,output_shape,crop,axes].
extern "C" __global__ void tile_input(const REAL* input,REAL* tile,U n,const U* desc,const U* origin,U rank,U lanes,U source_lanes,U kernel){
 for(U i=tid();i<n;i+=step()){U q=i,si=0,s=1;bool valid=true;for(U d=rank;d-->0;){U a=desc[d],b=desc[rank+d],f=desc[2*rank+d],k=q%f;q/=f;bool axis=desc[5*rank+d]!=0;long long x;if(kernel)x=axis?(long long)k:(long long)(origin[d]+k);else x=axis?(long long)origin[d]+(long long)desc[4*rank+d]-(long long)(b-1)+(long long)k:(long long)(origin[d]+k);U extent=kernel?b:a;if(x<0||(U)x>=extent)valid=false;else si+=(U)x*s;s*=extent;}for(U j=0;j<lanes;j++)tile[i*lanes+j]=valid&&j<source_lanes?input[si*source_lanes+j]:(REAL)0;}
}
extern "C" __global__ void tile_scatter(const REAL* tile,REAL* output,U n,const U* desc,const U* origin,U rank,U lanes,U destination_lanes,U accumulate,double t){
 for(U i=tid();i<n;i+=step()){U q=i,oi=0,ti=0,os=1,ts=1;bool valid=true;for(U d=rank;d-->0;){U b=desc[rank+d],f=desc[2*rank+d],o=desc[3*rank+d];bool axis=desc[5*rank+d]!=0;U keep=axis?f-b+1:f,k=q%keep;q/=keep;U x=origin[d]+k;if(x>=o)valid=false;oi+=x*os;os*=o;ti+=(axis?k+b-1:k)*ts;ts*=f;}if(valid)for(U j=0;j<destination_lanes;j++){REAL v=tile[ti*lanes+j];if(t>=0&&fabs(v)<=(REAL)t)v=0;if(accumulate)output[oi*destination_lanes+j]+=v;else output[oi*destination_lanes+j]=v;}}
}
extern "C" __global__ void tile_axpby(const REAL* source,REAL* destination,U n,const U* desc,const U* origin,U rank,U lanes,double alpha,double beta){
 for(U i=tid();i<n;i+=step()){U q=i,oi=0,s=1;bool valid=true;for(U d=rank;d-->0;){U b=desc[rank+d],f=desc[2*rank+d],o=desc[3*rank+d];U keep=desc[5*rank+d]?f-b+1:f,k=q%keep;q/=keep;U x=origin[d]+k;if(x>=o)valid=false;oi+=x*s;s*=o;}if(valid)for(U j=0;j<lanes;j++){U k=oi*lanes+j;REAL a=alpha==0?(REAL)0:(REAL)alpha*destination[k];REAL b=beta==0?(REAL)0:(REAL)beta*source[k];destination[k]=a+b;}}
}
// Exact IEEE floating-key radix order statistics. Histograms use integer atomics
// only. Both middle order statistics are selected independently on the device.
__device__ U float_key(REAL v){
#if REAL_BITS == 32
 unsigned int b=__float_as_uint(v);return b&0x80000000u?(U)(~b):(U)(b^0x80000000u);
#else
 U b=(U)__double_as_longlong(v);return b&0x8000000000000000ull?~b:b^0x8000000000000000ull;
#endif
}
__device__ REAL key_float(U key){
#if REAL_BITS == 32
 unsigned int k=(unsigned int)key;return __uint_as_float(k&0x80000000u?k^0x80000000u:~k);
#else
 return __longlong_as_double((long long)(key&0x8000000000000000ull?key^0x8000000000000000ull:~key));
#endif
}
extern "C" __global__ void radix_init(U* state,U n){if(tid()==0){state[0]=state[1]=0;state[2]=(n-1)/2;state[3]=n/2;}}
extern "C" __global__ void radix_clear(U* hist){for(U i=tid();i<512;i+=step())hist[i]=0;}
extern "C" __global__ void radix_hist(const REAL* a,U n,const U* state,U* hist,U shift){
 U mask=shift+8>=REAL_BITS?0:(~(U)0)<<(shift+8);for(U i=tid();i<n;i+=step()){U k=float_key(a[i]);for(U j=0;j<2;j++)if((k&mask)==state[j])atomicAdd(hist+j*256+((k>>shift)&255),(U)1);}
}
extern "C" __global__ void radix_choose(U* state,const U* hist,U shift){U j=tid();if(j<2){U rank=state[2+j];for(U b=0;b<256;b++){U count=hist[j*256+b];if(rank<count){state[j]|=b<<shift;state[2+j]=rank;break;}rank-=count;}}}
extern "C" __global__ void radix_finish(const U* state,REAL* median){if(tid()==0){REAL a=key_float(state[0]),b=key_float(state[1]);median[0]=a*(REAL)0.5+b*(REAL)0.5;}}
extern "C" __global__ void abs_deviation(const REAL* a,REAL* b,U n,const REAL* median){for(U i=tid();i<n;i+=step())b[i]=fabs(a[i]-median[0]);}
// Sym4 highpass table comes from the independently published PyWavelets table.
// Half-point symmetric extension includes the terminal sample at both edges.
extern "C" __global__ void sym4(const REAL* a,REAL* b,U count,U length,U stride){
 const double h[8]={-0.032223100604042702,-0.012603967262037833,0.099219543576847216,0.29785779560527736,-0.80373875180591614,0.49761866763201545,0.02963552764599851,-0.075765714789273325};
 U out=(length+7)/2;for(U i=tid();i<count;i+=step()){U k=(i/stride)%out,outer=i/(stride*out),inner=i%stride;REAL sum=0;for(int j=0;j<8;j++){long long x=(long long)(2*k+1)-j,p=(long long)(2*length),u=x%p;if(u<0)u+=p;U r=(U)(u<(long long)length?u:p-1-u);sum+=(REAL)h[j]*a[(outer*length+r)*stride+inner];}b[i]=sum;}
}
