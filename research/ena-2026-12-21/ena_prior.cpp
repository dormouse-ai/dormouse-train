// ENA prior builder: PPM order 4 (Witten-Bell) top-M distributions over train.bin.
// Usage: ena_prior eval <heldout.bin> <train.bin> <sa.u32> <out_prefix> <M>
//        ena_prior train <starts.bin> <train.bin> <sa.u32> <out_prefix> <M>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <omp.h>
#include <parallel/algorithm>

static const int VOCAB = 32773;
static const int MAXL = 4;
static const uint64_t INVALID_KEY = UINT64_MAX;
static const uint32_t NOIDX = UINT32_MAX;

static double now_s(){using namespace std::chrono;return duration<double>(steady_clock::now().time_since_epoch()).count();}
static inline uint64_t splitmix64(uint64_t x){x+=0x9E3779B97F4A7C15ull;x=(x^(x>>30))*0xBF58476D1CE4E5B9ull;x=(x^(x>>27))*0x94D049BB133111EBull;return x^(x>>31);}

static std::vector<uint16_t> load_u16(const char* path, size_t* out_n=nullptr){
  FILE* f=fopen(path,"rb"); if(!f){perror(path); exit(1);} fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
  if(sz%2){fprintf(stderr,"odd size %s\n",path);exit(1);} std::vector<uint16_t> v((size_t)sz/2);
  if(fread(v.data(),2,v.size(),f)!=v.size()){fprintf(stderr,"short read %s\n",path);exit(1);} fclose(f); if(out_n)*out_n=v.size(); return v;
}
static std::vector<uint32_t> load_u32(const char* path, size_t expect){
  FILE* f=fopen(path,"rb"); if(!f){perror(path); exit(1);} std::vector<uint32_t> v(expect);
  if(fread(v.data(),4,v.size(),f)!=v.size()){fprintf(stderr,"short read sa\n");exit(1);} fclose(f); return v;
}
static std::vector<int64_t> load_i64(const char* path, size_t expect){
  FILE* f=fopen(path,"rb"); if(!f){perror(path); exit(1);} std::vector<int64_t> v(expect);
  if(fread(v.data(),8,v.size(),f)!=v.size()){fprintf(stderr,"short read starts\n");exit(1);} fclose(f); return v;
}

struct FlatMap {
  size_t mask=0; std::vector<uint64_t> keys; std::vector<uint32_t> vals;
  void init(size_t n){ size_t cap=16; while(cap < n*2 + 16) cap<<=1; mask=cap-1; keys.assign(cap, INVALID_KEY); vals.assign(cap, NOIDX); }
  inline void insert(uint64_t k, uint32_t v){ size_t i=(size_t)splitmix64(k)&mask; while(keys[i]!=INVALID_KEY){ i=(i+1)&mask; } keys[i]=k; vals[i]=v; }
  inline uint32_t get(uint64_t k) const { size_t i=(size_t)splitmix64(k)&mask; while(true){ uint64_t kk=keys[i]; if(kk==k) return vals[i]; if(kk==INVALID_KEY) return NOIDX; i=(i+1)&mask; } }
};

struct Level {
  int l=0;
  std::vector<uint64_t> keys;      // unique sorted
  FlatMap map;
  std::vector<uint64_t> off;       // C+1 offsets into runs (levels 1..3)
  std::vector<uint16_t> rtok;      // run token
  std::vector<uint32_t> rcnt;      // run count N_l(y)
  std::vector<uint32_t> rlo;       // SA interval start of prefix+y
  std::vector<float> rp;           // P_l(y)
  std::vector<uint16_t> top_ids;   // C*M
  std::vector<float> top_p;        // C*M
  std::vector<float> resid;        // C
  std::vector<uint32_t> suf;       // suffix context index in prev level (levels>1)
  std::vector<uint32_t> iv_lo, iv_hi; // interval per context (levels)
  std::vector<uint32_t> ncnt, vcnt;   // n_c, V_c
  size_t C() const { return keys.size(); }
};

static inline uint64_t mask_for_len(int l){ return l>=4 ? ~0ULL : ((1ULL<<(16*l))-1ULL); }

struct ThreadBuf {
  std::vector<uint32_t> seen;
  std::vector<float> cval;
  std::vector<uint32_t> cand;
  uint32_t stamp=0;
  ThreadBuf(): seen(VOCAB,0), cval(VOCAB,0.0f) { cand.reserve(256); }
  inline void next(){ if(++stamp==0){ std::fill(seen.begin(),seen.end(),0); stamp=1; } }
};

static void write_mmap_file(const std::string& path, size_t bytes, void** ptr){
  FILE* f=fopen(path.c_str(),"wb"); if(!f){perror(path.c_str()); exit(1);} if(ftruncate(fileno(f),(off_t)bytes)!=0){perror("ftruncate");exit(1);} fclose(f);
  int fd=open(path.c_str(),O_RDWR); if(fd<0){perror("open");exit(1);} void* p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0); close(fd);
  if(p==MAP_FAILED){perror("mmap");exit(1);} *ptr=p;
}

int main(int argc, char** argv){
  if(argc<7){fprintf(stderr,"usage: %s eval|train <in> <train.bin> <sa.u32> <out_prefix> <M>\n",argv[0]);return 2;}
  std::string mode=argv[1]; const char* in_path=argv[2]; const char* train_path=argv[3]; const char* sa_path=argv[4]; std::string out_prefix=argv[5]; int M=atoi(argv[6]);
  if(M<1||M>128){fprintf(stderr,"bad M\n");return 2;}
  size_t N=0; auto train=load_u16(train_path,&N);
  auto sa=load_u32(sa_path,N);
  fprintf(stderr,"loaded train=%zu sa=%zu M=%d mode=%s\n",N,sa.size(),M,mode.c_str());
  const uint16_t* tr=train.data(); const uint32_t* sap=sa.data();

  // p0 and unigram top-M
  std::vector<uint64_t> unig(VOCAB,0);
  for(size_t i=0;i<N;i++) unig[tr[i]]++;
  double denom = (double)N + 0.5*(double)VOCAB;
  std::vector<float> p0(VOCAB);
  for(int v=0;v<VOCAB;v++) p0[v]=(float)(((double)unig[v]+0.5)/denom);
  std::vector<uint16_t> p0_ids(M); std::vector<float> p0_vals(M);
  {
    std::vector<int> order(VOCAB); for(int v=0;v<VOCAB;v++) order[v]=v;
    std::partial_sort(order.begin(), order.begin()+M, order.end(), [&](int a,int b){ if(unig[a]!=unig[b]) return unig[a]>unig[b]; return a<b; });
    for(int j=0;j<M;j++){ p0_ids[j]=(uint16_t)order[j]; p0_vals[j]=p0[order[j]]; }
  }
  double p0_resid=1.0; for(int j=0;j<M;j++) p0_resid-=p0_vals[j]; if(p0_resid<1e-9) p0_resid=1e-9;

  // Build x_tokens and npos
  size_t npos=0; std::vector<uint16_t> xt;
  std::vector<int64_t> starts;
  if(mode=="eval"){
    size_t nh=0; auto held=load_u16(in_path,&nh);
    if(nh!=64*2049){fprintf(stderr,"heldout size %zu != 64*2049\n",nh);return 1;}
    npos=64*2048; xt.resize(npos);
    #pragma omp parallel for schedule(static)
    for(long long w=0;w<64;w++){
      size_t base=(size_t)w*2049, dst=(size_t)w*2048;
      for(int p=0;p<2048;p++) xt[dst+p]=held[base+p];
    }
    fprintf(stderr,"eval npos=%zu\n",npos);
  } else if(mode=="train"){
    starts=load_i64(in_path,4000);
    npos=4000ull*8192ull; xt.resize(npos);
    #pragma omp parallel for schedule(static)
    for(long long s=0;s<4000;s++){
      size_t st=(size_t)starts[s]; size_t dst=(size_t)s*8192;
      for(int j=0;j<8192;j++) xt[dst+j]=tr[st+j];
    }
    fprintf(stderr,"train npos=%zu\n",npos);
  } else { fprintf(stderr,"bad mode\n"); return 2; }

  // Output mmap
  size_t out_bytes_ids = npos*(size_t)M*sizeof(uint16_t);
  size_t out_bytes_logq = npos*(size_t)M*sizeof(float);
  size_t out_bytes_res = npos*sizeof(float);
  uint16_t* out_ids=nullptr; float* out_logq=nullptr; float* out_res=nullptr;
  write_mmap_file(out_prefix+".ids", out_bytes_ids, (void**)&out_ids);
  write_mmap_file(out_prefix+".logq", out_bytes_logq, (void**)&out_logq);
  write_mmap_file(out_prefix+".res", out_bytes_res, (void**)&out_res);
  fprintf(stderr,"output mmaps: ids %.2f GB logq %.2f GB res %.2f GB\n", out_bytes_ids/1e9, out_bytes_logq/1e9, out_bytes_res/1e9);

  std::vector<Level> lv(MAXL+1);
  std::vector<uint64_t> keys_buf(npos);
  double t_start=now_s();

  for(int l=1; l<=MAXL; l++){
    double t0=now_s();
    // generate keys for valid positions
    #pragma omp parallel for schedule(static)
    for(long long idx=0; idx<(long long)npos; idx++){
      int p=(int)(idx & 2047);
      if(p+1 < l){ keys_buf[idx]=INVALID_KEY; continue; }
      size_t doc_start=(size_t)idx - (size_t)p;
      uint64_t key=0;
      for(int j=l-1;j>=0;j--){ key=(key<<16) | (uint64_t)xt[doc_start + p - j]; }
      keys_buf[idx]=key;
    }
    // unique keys
    std::vector<uint64_t> uniq; uniq.reserve(npos/8+16);
    {
      std::vector<uint64_t> tmp; tmp.reserve(npos);
      for(size_t i=0;i<npos;i++) if(keys_buf[i]!=INVALID_KEY) tmp.push_back(keys_buf[i]);
      __gnu_parallel::sort(tmp.begin(), tmp.end());
      uniq.reserve(tmp.size());
      for(size_t i=0;i<tmp.size();i++) if(i==0 || tmp[i]!=tmp[i-1]) uniq.push_back(tmp[i]);
    }
    Level& L=lv[l];
    L.l=l; L.keys.swap(uniq);
    size_t C=L.C();
    L.map.init(C);
    for(long long i=0;i<(long long)C;i++) L.map.insert(L.keys[i], (uint32_t)i);
    L.suf.assign(C, NOIDX);
    L.iv_lo.assign(C,0); L.iv_hi.assign(C,0); L.ncnt.assign(C,0); L.vcnt.assign(C,0);
    if(l>1){
      Level& P=lv[l-1];
      #pragma omp parallel for schedule(static)
      for(long long i=0;i<(long long)C;i++){
        uint64_t sufkey = L.keys[i] & mask_for_len(l-1);
        uint32_t sidx = P.map.get(sufkey);
        if(sidx==NOIDX){ fprintf(stderr,"missing suffix at l=%d idx=%lld\n",l,(long long)i); }
        L.suf[i]=sidx;
      }
    }
    fprintf(stderr,"[l=%d] keys=%zu gen/uniq %.1fs\n", l, C, now_s()-t0);

    // Pass A: intervals + n,V
    double tA=now_s();
    #pragma omp parallel for schedule(dynamic, 64)
    for(long long idx=0; idx<(long long)C; idx++){
      uint64_t key=L.keys[idx];
      uint32_t lo=0, hi=0;
      if(l==1){
        uint32_t tok=(uint32_t)key;
        // lower_bound
        uint32_t a=0,b=(uint32_t)N;
        while(a<b){ uint32_t mid=a+(b-a)/2; uint32_t v=tr[sap[mid]]; if(v<tok) a=mid+1; else b=mid; }
        uint32_t l0=a; a=l0; b=(uint32_t)N;
        while(a<b){ uint32_t mid=a+(b-a)/2; uint32_t v=tr[sap[mid]]; if(v<=tok) a=mid+1; else b=mid; }
        lo=l0; hi=a;
      } else {
        Level& P=lv[l-1];
        uint64_t prefkey = key >> 16;
        uint32_t pidx = P.map.get(prefkey);
        if(pidx!=NOIDX){
          uint16_t y=(uint16_t)(key & 0xFFFF);
          uint64_t a=P.off[pidx], b=P.off[pidx+1];
          // binary search y in P.rtok[a:b]
          uint64_t lo_i=a, hi_i=b;
          while(lo_i<hi_i){ uint64_t mid=lo_i+(hi_i-lo_i)/2; if(P.rtok[mid] < y) lo_i=mid+1; else hi_i=mid; }
          if(lo_i<b && P.rtok[lo_i]==y){ lo=P.rlo[lo_i]; hi=lo+P.rcnt[lo_i]; }
        }
      }
      L.iv_lo[idx]=lo; L.iv_hi[idx]=hi;
      if(lo>=hi){ L.ncnt[idx]=0; L.vcnt[idx]=0; continue; }
      uint32_t n=0,V=0; uint16_t prev=0xFFFF; bool have=false;
      for(uint32_t i=lo;i<hi;i++){
        uint32_t pos=sap[i];
        if((size_t)pos + (size_t)l >= N) continue;
        uint16_t y=tr[pos+l];
        n++;
        if(!have || y!=prev){ V++; prev=y; have=true; }
      }
      L.ncnt[idx]=n; L.vcnt[idx]=V;
    }
    fprintf(stderr,"[l=%d] passA %.1fs\n", l, now_s()-tA);

    // allocate runs for l<=3
    if(l<=3){
      L.off.assign(C+1,0);
      for(size_t i=0;i<C;i++) L.off[i+1]=L.off[i]+L.vcnt[i];
      size_t E=L.off[C];
      L.rtok.resize(E); L.rcnt.resize(E); L.rlo.resize(E); L.rp.resize(E);
      fprintf(stderr,"[l=%d] runs E=%zu (%.2f GB)\n", l, E, E*(2.0+4+4+4)/1e9);
    }
    L.top_ids.resize(C*(size_t)M); L.top_p.resize(C*(size_t)M); L.resid.resize(C);

    // Pass B
    double tB=now_s();
    // CSR for level 4 positions (p>=3)
    std::vector<uint64_t> csr_off; std::vector<uint32_t> csr_pos;
    if(l==4){
      csr_off.assign(C+1,0);
      std::vector<uint32_t> cidx_arr(npos, NOIDX);
      #pragma omp parallel for schedule(static)
      for(long long idx=0; idx<(long long)npos; idx++){
        int p=(int)(idx & 2047);
        if(p+1>=4){ cidx_arr[idx]=L.map.get(keys_buf[idx]); }
      }
      for(size_t idx=0; idx<npos; idx++){ uint32_t c=cidx_arr[idx]; if(c!=NOIDX) csr_off[c+1]++; }
      for(size_t i=0;i<C;i++) csr_off[i+1]+=csr_off[i];
      csr_pos.resize(csr_off[C]);
      std::vector<uint64_t> cur(csr_off.begin(), csr_off.end()-1);
      for(size_t idx=0; idx<npos; idx++){ uint32_t c=cidx_arr[idx]; if(c!=NOIDX) csr_pos[cur[c]++]= (uint32_t)idx; }
      fprintf(stderr,"[l=4] csr valid=%zu\n", csr_pos.size());
    }

    #pragma omp parallel
    {
      ThreadBuf tb;
      #pragma omp for schedule(dynamic, 32)
      for(long long idx=0; idx<(long long)C; idx++){
        uint64_t key=L.keys[idx];
        uint32_t n=L.ncnt[idx], V=L.vcnt[idx];
        uint64_t runbase = (l<=3)? L.off[idx] : 0;
        uint64_t rpos = runbase;
        uint16_t* top_ids = &L.top_ids[(size_t)idx*M];
        float* top_p = &L.top_p[(size_t)idx*M];
        double sum_top=0.0;
        if(V==0){
          if(l==1){
            for(int j=0;j<M;j++){ top_ids[j]=p0_ids[j]; top_p[j]=p0_vals[j]; }
            L.resid[idx]=(float)p0_resid;
          } else {
            uint32_t sidx=L.suf[idx]; Level& P=lv[l-1];
            const uint16_t* sids=&P.top_ids[(size_t)sidx*M]; const float* sp=&P.top_p[(size_t)sidx*M];
            for(int j=0;j<M;j++){ top_ids[j]=sids[j]; top_p[j]=sp[j]; }
            L.resid[idx]=P.resid[sidx];
          }
          if(l==4){
            for(uint64_t g=csr_off[idx]; g<csr_off[idx+1]; g++){
              uint32_t pos=csr_pos[g];
              for(int j=0;j<M;j++){ out_ids[(size_t)pos*M+j]=top_ids[j]; out_logq[(size_t)pos*M+j]=logf(top_p[j]); }
              out_res[pos]=L.resid[idx];
            }
          }
          continue;
        }
        float b = (float)((double)V/((double)n+(double)V));
        tb.next();
        tb.cand.clear();
        if(l==1){
          for(int j=0;j<M;j++){
            uint16_t y=p0_ids[j]; float val=b*p0_vals[j];
            if(tb.seen[y]!=tb.stamp){ tb.seen[y]=tb.stamp; tb.cval[y]=val; tb.cand.push_back(y); }
            else if(val>tb.cval[y]) tb.cval[y]=val;
          }
        } else {
          uint32_t sidx=L.suf[idx]; Level& P=lv[l-1];
          const uint16_t* sids=&P.top_ids[(size_t)sidx*M]; const float* sp=&P.top_p[(size_t)sidx*M];
          for(int j=0;j<M;j++){
            uint16_t y=sids[j]; float val=b*sp[j];
            if(tb.seen[y]!=tb.stamp){ tb.seen[y]=tb.stamp; tb.cval[y]=val; tb.cand.push_back(y); }
            else if(val>tb.cval[y]) tb.cval[y]=val;
          }
        }
        // scan interval runs
        uint32_t lo=L.iv_lo[idx], hi=L.iv_hi[idx];
        uint32_t i=lo;
        while(i<hi){
          uint32_t pos=sap[i];
          if((size_t)pos + (size_t)l >= N){ i++; continue; }
          uint16_t y=tr[pos+l];
          uint32_t j=i+1; uint32_t cnt=1;
          while(j<hi){
            uint32_t p2=sap[j];
            if((size_t)p2 + (size_t)l >= N) break;
            if(tr[p2+l]!=y) break;
            cnt++; j++;
          }
          // if j<hi and skipped trailing invalid? invalid suffix is at most first; handle: continue grouping if invalid? trailing invalid only at start, so fine.
          float Pv;
          if(l==1){
            Pv=(float)(((double)cnt + (double)V*(double)p0[y])/((double)n+(double)V));
          } else {
            uint32_t sidx=L.suf[idx]; Level& P=lv[l-1];
            uint64_t a=P.off[sidx], bnd=P.off[sidx+1];
            uint64_t lo_i=a, hi_i=bnd;
            while(lo_i<hi_i){ uint64_t mid=lo_i+(hi_i-lo_i)/2; if(P.rtok[mid]<y) lo_i=mid+1; else hi_i=mid; }
            float Pprev=0.0f;
            if(lo_i<bnd && P.rtok[lo_i]==y) Pprev=P.rp[lo_i];
            else { fprintf(stderr,"missing follower P l=%d idx=%lld y=%u\n",l,idx,y); }
            Pv=(float)(((double)cnt + (double)V*(double)Pprev)/((double)n+(double)V));
          }
          if(l<=3){
            L.rtok[rpos]=y; L.rcnt[rpos]=cnt; L.rlo[rpos]=i; L.rp[rpos]=Pv; rpos++;
          }
          if(tb.seen[y]!=tb.stamp){ tb.seen[y]=tb.stamp; tb.cval[y]=Pv; tb.cand.push_back(y); }
          else if(Pv>tb.cval[y]) tb.cval[y]=Pv;
          i=j;
        }
        // select top M
        size_t nc=tb.cand.size();
        auto cmp=[&](uint32_t a, uint32_t b){ return tb.cval[a]>tb.cval[b]; };
        if(nc>M){ std::nth_element(tb.cand.begin(), tb.cand.begin()+M, tb.cand.end(), cmp); nc=M; }
        if(nc>1) std::sort(tb.cand.begin(), tb.cand.begin()+nc, cmp);
        for(int j=0;j<M;j++){
          if((size_t)j<nc){ uint16_t y=(uint16_t)tb.cand[j]; top_ids[j]=y; top_p[j]=tb.cval[y]; sum_top+=top_p[j]; }
          else { top_ids[j]=0; top_p[j]=0.0f; }
        }
        double res=1.0-sum_top; if(res<1e-9) res=1e-9;
        L.resid[idx]=(float)res;
        if(l==4){
          for(uint64_t g=csr_off[idx]; g<csr_off[idx+1]; g++){
            uint32_t pos=csr_pos[g];
            for(int j=0;j<M;j++){ out_ids[(size_t)pos*M+j]=top_ids[j]; out_logq[(size_t)pos*M+j]=logf(top_p[j]); }
            out_res[pos]=(float)res;
          }
        }
      }
    }
    fprintf(stderr,"[l=%d] passB %.1fs\n", l, now_s()-tB);
    // free level l-2 if l>=3? level l+1 needs only level l; top arrays of earlier needed for short output only levels 1..3; keep small levels1..3.
    if(l==4){
      // free level1 runs? not needed further
      lv[1].rtok.clear(); lv[1].rcnt.clear(); lv[1].rlo.clear(); lv[1].rp.clear(); lv[1].off.clear();
      lv[2].rtok.clear(); lv[2].rcnt.clear(); lv[2].rlo.clear(); lv[2].rp.clear(); lv[2].off.clear();
      lv[3].rtok.clear(); lv[3].rcnt.clear(); lv[3].rlo.clear(); lv[3].rp.clear(); lv[3].off.clear();
    }
  }

  // write short positions p<3 (l_max=p+1) from levels 1..3 top arrays
  #pragma omp parallel for schedule(static)
  for(long long idx=0; idx<(long long)npos; idx++){
    int p=(int)(idx & 2047);
    if(p>=3) continue;
    int l=p+1;
    Level& L=lv[l];
    uint64_t key=keys_buf[idx]; // keys_buf currently holds level4 keys -> recompute
    size_t doc_start=(size_t)idx-(size_t)p;
    key=0;
    for(int j=l-1;j>=0;j--) key=(key<<16)|(uint64_t)xt[doc_start+p-j];
    uint32_t cidx=L.map.get(key);
    if(cidx==NOIDX){ fprintf(stderr,"short pos missing ctx\n"); continue; }
    const uint16_t* sids=&L.top_ids[(size_t)cidx*M]; const float* sp=&L.top_p[(size_t)cidx*M];
    for(int j=0;j<M;j++){ out_ids[(size_t)idx*M+j]=sids[j]; out_logq[(size_t)idx*M+j]=logf(sp[j]); }
    out_res[idx]=L.resid[cidx];
  }
  fprintf(stderr,"done total %.1fs\n", now_s()-t_start);
  return 0;
}
