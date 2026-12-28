#include <string>
// Exact solver for two equiprobable chemistries with identical stone encoding.
// Scores in half points when aggregating across the two hypotheses.
#include <algorithm>
#include <array>
#include <iostream>
#include <unordered_map>
using namespace std;
using Stones = array<int,3>;
struct Values {int safe, info;};
int minimum_left;
int trans[2][8][6];
unordered_map<unsigned long long,int> known[2];
unordered_map<unsigned long long,Values> uncertain;

int left(unsigned c) {
    int total=0;
    for (;c;c>>=4) total+=c&15u;
    return total;
}
int bank(Stones s) {
    int score=0;
    for (int x:s) {
        int value=2*__builtin_popcount(x)-3;
        score+=value==3 ? 15 : max(value,0);
    }
    return score;
}
unsigned long long key(Stones s, unsigned long long c) {
    return (((c*8+s[0])*8+s[1])*8+s[2]);
}
Stones move_one(Stones s,int i,int dst) {
    s[i]=dst;
    sort(s.begin(),s.end());
    return s;
}
int oracle(int h,Stones s,unsigned c) {
    auto k=key(s,c);
    auto it=known[h].find(k);
    if(it!=known[h].end()) return it->second;
    int best=bank(s);
    if (left(c)<=minimum_left) return best;
    for(int i=0;i<3 && best<45;i++) {
        if(s[i]==7 || (i && s[i]==s[i-1])) continue;
        for(int p=0;p<6;p++) {
            unsigned unit=1u<<(4*p);
            int dst=trans[h][s[i]][p];
            if(!(c & (15u*unit)) || dst==s[i]) continue;
            best=max(best,oracle(h,move_one(s,i,dst),c-unit));
        }
    }
    return known[h][k]=best;
}
Values solve(Stones s,unsigned c) {
    auto k=key(s,c);
    auto it=uncertain.find(k);
    if(it!=uncertain.end()) return it->second;
    Values best{2*bank(s),-1};
    if(left(c)<=minimum_left) return best;
    for(int i=0;i<3;i++) {
        if(i && s[i]==s[i-1]) continue;
        for(int p=0;p<6;p++) {
            unsigned unit=1u<<(4*p);
            if(!(c & (15u*unit))) continue;
            int x=trans[0][s[i]][p], y=trans[1][s[i]][p];
            if(x!=y) {
                int value=oracle(0,move_one(s,i,x),c-unit)+oracle(1,move_one(s,i,y),c-unit);
                best.info=max(best.info,value);
            } else if(x!=s[i]) {
                Values sub=solve(move_one(s,i,x),c-unit);
                best.safe=max(best.safe,sub.safe);
                best.info=max(best.info,sub.info);
            }
        }
    }
    return uncertain[k]=best;
}
int main(int argc,char **argv) {
    int cap=argc>1 ? stoi(argv[1]) : 12;
    int trials;
    while(cin>>trials) {
        for(auto &t:trans) for(auto &row:t) for(int &dst:row) cin>>dst;
        for(int t=0;t<trials;t++) {
            Stones s;
            for(int &x:s) cin>>x;
            sort(s.begin(),s.end());
            unsigned c=0;
            for(int p=0;p<6;p++) {
                int count;
                if(!(cin>>count) || count<0 || count>12) return 1;
                c+=unsigned(count)<<(4*p);
            }
            minimum_left=left(c)-cap;
            known[0].clear(); known[1].clear(); uncertain.clear();
            auto v=solve(s,c);
            cout<<v.safe<<' '<<v.info<<' '<<oracle(0,s,c)<<' '<<oracle(1,s,c)<<'\n';
        }
    }
}
