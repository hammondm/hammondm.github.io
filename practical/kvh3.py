from pyfoma import FST

def iterate(fst,s):
	a = s
	b = list(fst.generate(s))[0]
	while b != a:
		a = b
		b = list(fst.generate(a))[0]
	return b

inputs = """
ajdQQ
bekitRR
uzatRR
tOlQQ
ajdLp
bekitHp
uzatHp
tOlLp
ajdQQdLmHn
bekitRRdLmHn
uzatRRdLmHn
tOlQQdLmHn
ajdQQdLbHz
bekitRRdLbHz
uzatRRdLbHz
tOlQQdLbHz
ajdQQdLsHN
bekitRRdLsHN
uzatRRdLsHN
tOlQQdLsHN
ajdQQdLsHNLr
bekitRRdLsHNLr
uzatRRdLsHNLr
tOlQQdLsHNLr
ajdQQdLsHz
bekitRRdLsHz
uzatRRdLsHz
tOlQQdLsHz
ajdQQdL
bekitRRdL
uzatRRdL
tOlQQdL
"""
inputs = inputs.split('\n')[1:-1]

c = FST.re("[^aeiouOUIRQHL]*")

#lemma suffix
hru = FST.re("$^rewrite((R):u / [ouaI] $c _)",{'c':c})
hrU = FST.re("$^rewrite((R):U / [OUei] $c _)",{'c':c})
lro = FST.re("$^rewrite((Q):o / [ouaI] $c _)",{'c':c})
lrO = FST.re("$^rewrite((Q):O / [OUei] $c _)",{'c':c})

#high vowel suffixes
hu = FST.re("$^rewrite(H:u / [uo] $c _)",{'c':c})
hi = FST.re("$^rewrite(H:i / [ie] $c _)",{'c':c})
hU = FST.re("$^rewrite(H:U / [UO] $c _)",{'c':c})
hI = FST.re("$^rewrite(H:I / [aI] $c _)",{'c':c})

#low vowel suffixes
lo = FST.re("$^rewrite(L:o / o $c _)",{'c':c})
le = FST.re("$^rewrite(L:e / [ie] $c _)",{'c':c})
la = FST.re("$^rewrite(L:a / [uaI] $c _)",{'c':c})
lO = FST.re("$^rewrite(L:O / [UO] $c _)",{'c':c})

vh = FST.re(
	"$hru @ $hrU @ $lro @ $lrO @ " +
	"$hu @ $hi @ $hU @ $hI @ " +
	"$lo @ $le @ $la @ $lO",
	{'hru':hru,'hrU':hrU,'lro':lro,'lrO':lrO,
	'hu':hu,'hi':hi,'hU':hU,'hI':hI,
	'lo':lo,'le':le,'la':la,'lO':lO}
)

for i in inputs:
	res = iterate(vh,i)
	print(f'{i} -> {res}')

