// Phase-B real-weight benchmark: serialized asymmetric W3 against the shipped W4 CUDA kernel.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "../kernels/w3c_gemv.h"

void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum,
                               int M, int K, cudaStream_t st);

#define CK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_));exit(1);} } while(0)

#pragma pack(push, 1)
struct Header {
    char magic[8];
    uint32_t version, n, k, group, aux, flags, reserved;
    uint64_t b0, b1, b2;
    uint32_t padding;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 64, "file header must be 64 bytes");

template <class T> std::vector<T> read_vec(std::ifstream& f, uint64_t bytes) {
    if (bytes % sizeof(T)) { fprintf(stderr, "unaligned blob\n"); exit(1); }
    std::vector<T> v(bytes / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), bytes);
    if (!f) { fprintf(stderr, "short read\n"); exit(1); }
    return v;
}

struct Weights { Header h{}; std::vector<uint32_t> q; std::vector<__half> s, o; };
struct Acts { Header h{}; std::vector<int8_t> a; std::vector<float> xs; std::vector<int32_t> asum; };
struct Inputs { Header h{}; std::vector<__half> x; };

Weights load_weights(const std::string& p, const char* magic) {
    std::ifstream f(p, std::ios::binary); if (!f) { perror(p.c_str()); exit(1); }
    Weights w; f.read(reinterpret_cast<char*>(&w.h), sizeof(w.h));
    if (memcmp(w.h.magic, magic, 8) || w.h.version != 1 || w.h.group != 64) {
        fprintf(stderr, "bad weight header %s\n", p.c_str()); exit(1);
    }
    w.q = read_vec<uint32_t>(f, w.h.b0); w.s = read_vec<__half>(f, w.h.b1); w.o = read_vec<__half>(f, w.h.b2);
    if (f.peek() != EOF) { fprintf(stderr, "trailing bytes %s\n", p.c_str()); exit(1); }
    return w;
}

Acts load_acts(const std::string& p) {
    std::ifstream f(p, std::ios::binary); if (!f) { perror(p.c_str()); exit(1); }
    Acts x; f.read(reinterpret_cast<char*>(&x.h), sizeof(x.h));
    if (memcmp(x.h.magic, "ACTI8V1\0", 8) || x.h.version != 1 || x.h.group != 64) {
        fprintf(stderr, "bad activation header %s\n", p.c_str()); exit(1);
    }
    x.a = read_vec<int8_t>(f, x.h.b0); x.xs = read_vec<float>(f, x.h.b1); x.asum = read_vec<int32_t>(f, x.h.b2);
    return x;
}

Inputs load_inputs(const std::string& p) {
    std::ifstream f(p, std::ios::binary); if (!f) { perror(p.c_str()); exit(1); }
    Inputs x; f.read(reinterpret_cast<char*>(&x.h), sizeof(x.h));
    if (memcmp(x.h.magic, "XFP16V1\0", 8) || x.h.version != 1 || x.h.group != 64 || x.h.b1 || x.h.b2) {
        fprintf(stderr, "bad fp16 input header %s\n", p.c_str()); exit(1);
    }
    x.x = read_vec<__half>(f, x.h.b0);
    if (f.peek() != EOF) { fprintf(stderr, "trailing bytes %s\n", p.c_str()); exit(1); }
    return x;
}

template <class T> T* dev_copy(const std::vector<T>& h) {
    T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice)); return d;
}

static uint8_t w3code(const std::vector<uint32_t>& w, int N, int c, int kk, int n) {
    const int j=kk/4, b=kk%4;
    uint32_t lo=(w[(size_t)(c*6+j/4)*N+n]>>(8*b+2*(j%4)))&3u;
    uint32_t hi=(w[(size_t)(c*6+4+j/8)*N+n]>>(8*b+j%8))&1u;
    return (uint8_t)(lo|(hi<<2));
}

static uint8_t w4code(const std::vector<uint32_t>& w, int N, int k, int n) {
    static const int slot[8]={0,2,4,6,1,3,5,7};
    return (uint8_t)((w[(size_t)(k/8)*N+n]>>(4*slot[k%8]))&15u);
}

static std::vector<double> cpu_w3(const Weights& w, const Acts& x, int m) {
    const int N=w.h.n,K=w.h.k,nch=K/64; std::vector<double> y(N);
    for(int n=0;n<N;++n) for(int c=0;c<nch;++c){
        long long dot=0; for(int kk=0;kk<64;++kk) dot+=(long long)x.a[(size_t)m*K+c*64+kk]*w3code(w.q,N,c,kk,n);
        y[n]+=(double)x.xs[(size_t)m*nch+c]*(__half2float(w.s[(size_t)c*N+n])*dot+
              __half2float(w.o[(size_t)c*N+n])*(double)x.asum[(size_t)m*nch+c]);
    } return y;
}

static std::vector<double> cpu_w4(const Weights& w, const Acts& x, int m) {
    const int N=w.h.n,K=w.h.k,nch=K/64; std::vector<double> y(N);
    for(int n=0;n<N;++n) for(int c=0;c<nch;++c){
        long long dot=0; for(int kk=0;kk<64;++kk) dot+=(long long)x.a[(size_t)m*K+c*64+kk]*w4code(w.q,N,c*64+kk,n);
        y[n]+=(double)x.xs[(size_t)m*nch+c]*(__half2float(w.s[(size_t)c*N+n])*dot+
              __half2float(w.o[(size_t)c*N+n])*(double)x.asum[(size_t)m*nch+c]);
    } return y;
}

struct Err { double max_abs=0, max_rel_l2=0, min_cos=1; };
static void compare(Err& z, const std::vector<double>& ref, const std::vector<__half>& got) {
    double d2=0,r2=0,dot=0,g2=0;
    for(size_t i=0;i<ref.size();++i){ double g=__half2float(got[i]),d=g-ref[i]; z.max_abs=std::max(z.max_abs,std::abs(d)); d2+=d*d;r2+=ref[i]*ref[i];dot+=g*ref[i];g2+=g*g; }
    z.max_rel_l2=std::max(z.max_rel_l2,std::sqrt(d2/std::max(r2,1e-30)));
    z.min_cos=std::min(z.min_cos,dot/std::sqrt(std::max(g2*r2,1e-30)));
}

struct ActErr { size_t q_bad=0, sum_bad=0, scale_bit_bad=0; double scale_max_abs=0, scale_max_rel=0; };
static ActErr compare_acts(const Acts& ref, const std::vector<int8_t>& q,
                           const std::vector<float>& xs, const std::vector<int32_t>& sums) {
    ActErr e;
    for (size_t i=0;i<q.size();++i) e.q_bad += q[i] != ref.a[i];
    for (size_t i=0;i<sums.size();++i) e.sum_bad += sums[i] != ref.asum[i];
    for (size_t i=0;i<xs.size();++i) {
        e.scale_bit_bad += std::memcmp(&xs[i], &ref.xs[i], sizeof(float)) != 0;
        const double d=std::abs((double)xs[i]-ref.xs[i]);
        e.scale_max_abs=std::max(e.scale_max_abs,d);
        e.scale_max_rel=std::max(e.scale_max_rel,d/std::max(std::abs((double)ref.xs[i]),1e-30));
    }
    return e;
}

static bool staged_debug(const Weights& w, const Acts& x, const W3AArgs& p,
                         __half* dy, cudaStream_t st) {
    const int N=w.h.n,K=w.h.k,nch=K/64;
    int32_t* ddot; float *dgroup,*dsum;
    CK(cudaMalloc(&ddot,nch*sizeof(int32_t))); CK(cudaMalloc(&dgroup,nch*sizeof(float)));
    CK(cudaMalloc(&dsum,sizeof(float)));
    launch_w3a_gemv(p,st);
    std::vector<__half> fast(N); CK(cudaMemcpyAsync(fast.data(),dy,N*2,cudaMemcpyDeviceToHost,st));
    CK(cudaStreamSynchronize(st));
    long long dot_bad=0; double group_max_abs=0,sum_max_abs=0,half_max_abs=0;
    const int cols[3]={0,N/2,N-1};
    for(int z=0;z<3;++z){
        const int n=cols[z]; launch_w3a_debug(p,n,ddot,dgroup,dsum,st);
        std::vector<int32_t> gd(nch); std::vector<float> gv(nch); float gs=0;
        CK(cudaMemcpyAsync(gd.data(),ddot,nch*4,cudaMemcpyDeviceToHost,st));
        CK(cudaMemcpyAsync(gv.data(),dgroup,nch*4,cudaMemcpyDeviceToHost,st));
        CK(cudaMemcpyAsync(&gs,dsum,4,cudaMemcpyDeviceToHost,st)); CK(cudaStreamSynchronize(st));
        float cpu_sum=0;
        for(int c=0;c<nch;++c){
            int dot=0; for(int kk=0;kk<64;++kk) dot+=(int)x.a[c*64+kk]*(int)w3code(w.q,N,c,kk,n);
            dot_bad += gd[c]!=dot;
            const float cv=x.xs[c]*(__half2float(w.s[(size_t)c*N+n])*(float)dot+
                           __half2float(w.o[(size_t)c*N+n])*(float)x.asum[c]);
            group_max_abs=std::max(group_max_abs,std::abs((double)gv[c]-cv)); cpu_sum+=cv;
        }
        sum_max_abs=std::max(sum_max_abs,std::abs((double)gs-cpu_sum));
        half_max_abs=std::max(half_max_abs,std::abs((double)__half2float(fast[n])-gs));
    }
    cudaFree(ddot);cudaFree(dgroup);cudaFree(dsum);
    printf("# stagedebug scalar-decode cols 0,%d,%d dot_mismatches %lld group_maxabs %.3e ordered_sum_maxabs %.3e fp16_store_maxabs %.3e\n",
           N/2,N-1,dot_bad,group_max_abs,sum_max_abs,half_max_abs);
    return dot_bad==0 && group_max_abs<2e-5 && sum_max_abs<2e-5;
}

int main(int argc,char**argv){
    const std::string root=argc>1?argv[1]:"research/w3/artifacts/phaseB/real_l14";
    const int rounds=argc>2?atoi(argv[2]):9,iters=argc>3?atoi(argv[3]):100;
    if(argc>4 && !freopen(argv[4],"w",stdout)){perror(argv[4]);return 1;}
    const char* tags[]={"down","gate","up","q","k","o"};
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop,0));
    int bus=0,memkhz=0; CK(cudaDeviceGetAttribute(&bus,cudaDevAttrGlobalMemoryBusWidth,0)); CK(cudaDeviceGetAttribute(&memkhz,cudaDevAttrMemoryClockRate,0));
    printf("# device %s SMs %d L2 %d KB bus %d-bit mem %d kHz nominal %.1f GB/s\n",prop.name,prop.multiProcessorCount,prop.l2CacheSize/1024,bus,memkhz,2.0*memkhz*1000.0*(bus/8)/1e9);
    printf("# real BF16-derived weights; captured BF16-model activation vectors; rounds %d x %d\n",rounds,iters);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking)); int failures=0;
    for(const char* tag:tags){
        Weights w3=load_weights(root+"/"+tag+".w3a","W3ASYM1\0"),w4=load_weights(root+"/"+tag+".w4r","W4REAL1\0"); Acts x=load_acts(root+"/"+tag+".act"); Inputs xin=load_inputs(root+"/"+tag+".xf16");
        const int N=w3.h.n,K=w3.h.k,M=x.h.aux,nch=K/64; if((int)w4.h.n!=N||(int)w4.h.k!=K||(int)x.h.n!=N||(int)x.h.k!=K){fprintf(stderr,"shape mismatch %s\n",tag);return 2;}
        if((int)xin.h.n!=N||(int)xin.h.k!=K||(int)xin.h.aux!=M||xin.x.size()!=(size_t)M*K){fprintf(stderr,"input shape mismatch %s\n",tag);return 2;}
        std::ifstream pf(root+"/"+tag+".w3py",std::ios::binary); std::vector<float> py(M*N); pf.read((char*)py.data(),py.size()*4); if(!pf){fprintf(stderr,"missing python output\n");return 2;}
        const double b3=w3.h.b0+w3.h.b1+w3.h.b2,b4=w4.h.b0+w4.h.b1+w4.h.b2;
        const int copies=std::max(2,(int)std::ceil(48e6/b3));
        std::vector<uint32_t*> dq3(copies),dq4(copies); std::vector<__half*> ds3(copies),do3(copies),ds4(copies),do4(copies);
        for(int c=0;c<copies;++c){dq3[c]=dev_copy(w3.q);ds3[c]=dev_copy(w3.s);do3[c]=dev_copy(w3.o);dq4[c]=dev_copy(w4.q);ds4[c]=dev_copy(w4.s);do4[c]=dev_copy(w4.o);}
        __half* dxin=dev_copy(xin.x); int32_t* da; float* dxs; int32_t* das;
        CK(cudaMalloc(&da,(size_t)M*K)); CK(cudaMalloc(&dxs,(size_t)M*nch*4)); CK(cudaMalloc(&das,(size_t)M*nch*4));
        launch_quantize_per_token(dxin,da,dxs,das,M,K,st);
        std::vector<int8_t> aq((size_t)M*K);std::vector<float> ax((size_t)M*nch);std::vector<int32_t> as((size_t)M*nch);
        CK(cudaMemcpyAsync(aq.data(),da,(size_t)M*K,cudaMemcpyDeviceToHost,st));CK(cudaMemcpyAsync(ax.data(),dxs,(size_t)M*nch*4,cudaMemcpyDeviceToHost,st));CK(cudaMemcpyAsync(as.data(),das,(size_t)M*nch*4,cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));
        ActErr ae=compare_acts(x,aq,ax,as); bool actok=ae.q_bad==0&&ae.sum_bad==0&&ae.scale_max_rel<2e-6; failures+=!actok;
        printf("\n## %s K=%d N=%d W3 %.6f bpw W4 %.6f bpw copies %d\n",tag,K,N,8*b3/(N*K),8*b4/(N*K),copies);
        printf("# actquant CUDA/Python q_mismatches %zu/%zu sum_mismatches %zu/%zu scale_bit_mismatches %zu/%zu scale_maxabs %.3e rel %.3e %s\n",
               ae.q_bad,aq.size(),ae.sum_bad,as.size(),ae.scale_bit_bad,ax.size(),ae.scale_max_abs,ae.scale_max_rel,actok?"OK":"FAIL");
        __half* dy;CK(cudaMalloc(&dy,N*2));
        auto a3=[&](int cp,int m){return W3AArgs{da+(size_t)m*K/4,dxs+(size_t)m*nch,das+(size_t)m*nch,dq3[cp],ds3[cp],do3[cp],dy,N,K};};
        Err e3,e4; double pymax=0;
        for(int m=0;m<M;++m){
            auto r3=cpu_w3(w3,x,m),r4=cpu_w4(w4,x,m); for(int n=0;n<N;++n)pymax=std::max(pymax,std::abs(r3[n]-py[(size_t)m*N+n]));
            launch_w3a_gemv(a3(0,m),st);std::vector<__half> gy(N);CK(cudaMemcpyAsync(gy.data(),dy,N*2,cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));compare(e3,r3,gy);
            launch_qlinear(4,da+(size_t)m*K/4,dxs+(size_t)m*nch,das+(size_t)m*nch,dq4[0],ds4[0],do4[0],nullptr,dy,1,N,K,64,st);CK(cudaMemcpyAsync(gy.data(),dy,N*2,cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));compare(e4,r4,gy);
        }
        bool stageok=staged_debug(w3,x,a3(0,0),dy,st);
        bool ok=e3.max_rel_l2<0.002&&e4.max_rel_l2<0.002&&pymax<2e-4&&stageok;failures+=!ok;
        printf("# correctness W3 cuda/cpu maxabs %.3e relL2 %.3e mincos %.9f; CPU/Python maxabs %.3e\n",e3.max_abs,e3.max_rel_l2,e3.min_cos,pymax);
        printf("# correctness W4 cuda/cpu maxabs %.3e relL2 %.3e mincos %.9f %s\n",e4.max_abs,e4.max_rel_l2,e4.min_cos,ok?"OK":"FAIL");
        auto fw4=[&](int cp){launch_qlinear(4,da,dxs,das,dq4[cp],ds4[cp],do4[cp],nullptr,dy,1,N,K,64,st);};
        auto fw3=[&](int cp){launch_w3a_gemv(a3(cp,0),st);};
        std::function<void(int)> fn[2]={fw4,fw3}; double bytes[2]={b4,b3}; const char* names[2]={"W4 shipped real","W3 asym RTN real"};
        std::vector<cudaGraphExec_t> ex(2);
        for(int v=0;v<2;++v){cudaGraph_t g;CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));for(int i=0;i<iters;++i)fn[v](i%copies);CK(cudaStreamEndCapture(st,&g));CK(cudaGraphInstantiate(&ex[v],g,0));CK(cudaGraphDestroy(g));CK(cudaGraphLaunch(ex[v],st));}CK(cudaStreamSynchronize(st));
        std::vector<double> us[2];cudaEvent_t e0,e1;CK(cudaEventCreate(&e0));CK(cudaEventCreate(&e1));
        for(int r=0;r<rounds;++r)for(int z=0;z<2;++z){int v=(z+r)%2;CK(cudaEventRecord(e0,st));CK(cudaGraphLaunch(ex[v],st));CK(cudaEventRecord(e1,st));CK(cudaEventSynchronize(e1));float ms;CK(cudaEventElapsedTime(&ms,e0,e1));us[v].push_back(ms*1000/iters);}
        for(int v=0;v<2;++v){auto t=us[v];std::sort(t.begin(),t.end());std::vector<double> rat;for(int r=0;r<rounds;++r)rat.push_back(us[0][r]/us[v][r]);std::sort(rat.begin(),rat.end());double med=t[rounds/2],p95=t[std::min(rounds-1,(int)std::ceil(.95*rounds)-1)];printf("@json {\"shape\":\"%s\",\"variant\":\"%s\",\"med_us\":%.4f,\"p95_us\":%.4f,\"bytes\":%.0f,\"GBps\":%.3f,\"speedup_vs_w4\":%.5f}\n",tag,names[v],med,p95,bytes[v],bytes[v]/med/1e3,rat[rounds/2]);}
        for(auto z:ex)cudaGraphExecDestroy(z);cudaEventDestroy(e0);cudaEventDestroy(e1);
        for(int c=0;c<copies;++c){cudaFree(dq3[c]);cudaFree(ds3[c]);cudaFree(do3[c]);cudaFree(dq4[c]);cudaFree(ds4[c]);cudaFree(do4[c]);}cudaFree(dxin);cudaFree(da);cudaFree(dxs);cudaFree(das);cudaFree(dy);
    }
    cudaStreamDestroy(st);printf("\n# correctness failures: %d\n",failures);return failures?2:0;
}
