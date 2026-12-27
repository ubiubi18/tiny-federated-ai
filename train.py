from numpy import*
q=lambda x:(x+256-(x<0))//512
def f(d):
 a,b=A+0,B+0
 for x,y in d+d[::-1]:
  h=r_[maximum(a@x,0),32768]
  s=2*b@h;s[y]-=536870911;k=s.argmax()
  a+=q(((b[y]-b[k])*(h>0))[:-1,None]*x)
  b[y]+=q(h);b[k]-=q(h)
 return r_[a.flat,b.flat]
M=(sum([*map(f,D)],0)+2)//5