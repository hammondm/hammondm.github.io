from itertools import pairwise

#items = ['a', 'b', 'c', 'd']
#pairs = list(pairwise(items))
# Output: [('a', 'b'), ('b', 'c'), ('c', 'd')]

f = open('kir_cyrl_broad.tsv','r')
t = f.read()
f.close()

lines = t.split('\n')[:-1]

#u,q,ø,t͡ɕ,ʲo,p,β,ɣ,r,ɯ,eː,yː,sː,øː,n,h,ʂ,f,d,ɑː,ʏ,ɡ,tʲ,
#qː,j,e,l,ɔ,ɢ,ǎ,oː,ɛ,mʲ,z,ŋ,œ,y,ʁ,a,w,β̞,d͡ʒ,c,ɾ,m,tː,ɘ,
#x,b,t͡ʃ,k,t,ʒ,ɫ,i,v,ɟ,χ,s,ɑ,uː,ʃ,t͡s,o,aː

vstr = "u,ø,ʲo,ɯ,eː,yː,øː,ɑː,ʏ,e,ɔ,ǎ,oː,ɛ,œ,y,a,ɘ,i,ɑ,uː,o,aː"
vs = set(vstr.split(','))

pairs = set()
for line in lines:
	_,trans = line.split('\t')
	sounds = trans.split(' ')
	res = [s for s in sounds if s in vs]
	ps = list(pairwise(res))
	for pair in ps:
		pairs.add(tuple(pair))

for pair in pairs:
	print(pair)

