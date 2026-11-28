#include <stdio.h>
#include <string.h>
#include <stdint.h>
#define MS __attribute__((ms_abi))
extern uint32_t MS pretok_next_len(const uint8_t*p,uint64_t n);
int main(){char line[4096];while(fgets(line,sizeof line,stdin)){ // hex-encoded input
  uint8_t b[2048];int n=0;for(char*c=line;c[0]&&c[1]&&c[0]!='\n';c+=2){unsigned v;sscanf(c,"%2x",&v);b[n++]=v;}
  int i=0;while(i<n){int l=pretok_next_len(b+i,n-i);printf("%d ",l);i+=l;}printf("\n");}}
