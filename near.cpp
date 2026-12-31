#include <bits/stdc++.h>
using namespace std;using U=uint64_t;
constexpr int K=12;
U mix(U z){z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
vector<U> grams(const string&t){vector<U>w,v;U p=0;for(unsigned char c:t){if(isalnum(c)||c>127)p=p*257+tolower(c);else if(p){w.push_back(p);p=0;}}if(p)w.push_back(p);for(int i=4;i<w.size();i++){U x=0;for(int j=4;j>=0;j--)x=x*1000003+w[i-j];v.push_back(x);}sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());return v;}
array<U,K> sig(const vector<U>&v){array<U,K> a;a.fill(~0ULL);for(U x:v)for(int j=0;j<K;j++)a[j]=min(a[j],mix(x+0x9e3779b97f4a7c15ULL*j));return a;}
float jac(const vector<U>&a,const vector<U>&b){size_t i=0,j=0,n=0;while(i<a.size()&&j<b.size()){if(a[i]==b[j]){i++;j++;n++;}else if(a[i]<b[j])i++;else j++;}return float(n)/max(size_t(1),a.size()+b.size()-n);}
int main(int argc,char**argv){if(argc!=3)return 1;ifstream f(argv[1]);vector<vector<U>> G;array<unordered_map<U,vector<int>>,K> idx;string t;while(getline(f,t)){auto g=grams(t);int n=G.size();if(!g.empty()){auto a=sig(g);for(int j=0;j<K;j++)idx[j][a[j]].push_back(n);}G.push_back(move(g));}cerr<<"dev "<<G.size()<<endl;f.close();f.open(argv[2]);int i=0;while(getline(f,t)){auto g=grams(t);auto a=sig(g);unordered_set<int> c;if(!g.empty())for(int j=0;j<K;j++){auto it=idx[j].find(a[j]);if(it!=idx[j].end())for(int n:it->second)c.insert(n);}for(int n:c){float s=jac(g,G[n]);if(s>=.8)cout<<i<<","<<n<<","<<s<<"\n";}i++;}cerr<<"test "<<i<<endl;}
