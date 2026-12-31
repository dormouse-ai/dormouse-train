#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#ifndef K
#define K 32
#endif
typedef struct { uint64_t h; int pos; int len; } Ent;
static int cmp(const void *a,const void *b){const Ent*x=a,*y=b; if(x->h<y->h)return -1; if(x->h>y->h)return 1; return x->pos-y->pos;}
int main(int argc,char**argv){
  const char*tr=argv[1]; const char*he=argv[2];
  FILE*f=fopen(he,"rb"); fseek(f,0,SEEK_END); long nb=ftell(f); fseek(f,0,SEEK_SET);
  uint16_t*h=malloc(nb); fread(h,1,nb,f); fclose(f); long nh=nb/2;
  long m=nh-K+1; Ent*hs=malloc(m*sizeof(Ent));
  uint64_t P=1099511628211ULL;
  for(long i=0;i<m;i++){uint64_t x=0; for(int j=0;j<K;j++){x=x*P + h[i+j];} hs[i].h=x; hs[i].pos=i; hs[i].len=nh;}
  qsort(hs,m,sizeof(Ent),cmp);
  f=fopen(tr,"rb"); fseek(f,0,SEEK_END); long tb=ftell(f); fseek(f,0,SEEK_SET);
  uint16_t*t=malloc(tb); fread(t,1,tb,f); fclose(f); long nt=tb/2;
  uint64_t PK=1; for(int j=0;j<K-1;j++) PK*=P;
  uint64_t cur=0; for(int j=0;j<K;j++) cur=cur*P+t[j];
  long hits=0;
  for(long i=0;i+K<=nt;i++){
    if(i>0) cur=(cur-(uint64_t)t[i-1]*PK)*P+t[i+K-1];
    long lo=0,hi=m;
    while(lo<hi){long mid=(lo+hi)/2; if(hs[mid].h<cur) lo=mid+1; else hi=mid;}
    while(lo<m && hs[lo].h==cur){
      long hp=hs[lo].pos;
      int ok=1; for(int j=0;j<K;j++) if(t[i+j]!=h[hp+j]) {ok=0;break;}
      if(ok){ hits++; if(hits<=40) printf("train_pos=%ld heldout_pos=%ld\n",i,hp); }
      lo++;
    }
  }
  fprintf(stderr,"hits=%ld positions\n",hits);
  return 0;
}
