import editdistance,random
from pyfoma import FST
import kfeatures as kf

filename = 'kir_cyrl_broad.tsv'

f = open(filename,'r')
t = f.read()
f.close()

lines = t.split('\n')[:-1]

rulelist = []

#rulelist.append(FST.re(".*"))
#total = 5600 (6.306306306306307)

#1-to-1 rules
rulelist.append(FST.re("$^rewrite(к:q)"))
#total = 5371 (6.048423423423423)
rulelist.append(FST.re("$^rewrite(с:s)"))
#total = 5229 (5.888513513513513)
rulelist.append(FST.re("$^rewrite(а:ɑ)"))
#total = 4804 (5.40990990990991)
rulelist.append(FST.re("$^rewrite(б:β)"))
#total = 4781 (5.384009009009009)
rulelist.append(FST.re("$^rewrite(з:z)"))
#total = 4683 (5.273648648648648)
rulelist.append(FST.re("$^rewrite(м:m)"))
#total = 4485 (5.050675675675675)
rulelist.append(FST.re("$^rewrite(и:i)"))
#total = 4230 (4.763513513513513)
rulelist.append(FST.re("$^rewrite(р:r)"))
#total = 3982 (4.4842342342342345)
rulelist.append(FST.re("$^rewrite(е:e)"))
#total = 3784 (4.261261261261262)
rulelist.append(FST.re("$^rewrite(д:d)"))
#total = 3638 (4.096846846846847)
rulelist.append(FST.re("$^rewrite(я:(ja))"))
#total = 3595 (4.048423423423423)
rulelist.append(FST.re("$^rewrite(т:t)"))
#total = 3318 (3.7364864864864864)
rulelist.append(FST.re("$^rewrite(ү:y)"))
#total = 3116 (3.509009009009009)
rulelist.append(FST.re("$^rewrite(ө:ø)"))
#total = 3009 (3.3885135135135136)
rulelist.append(FST.re("$^rewrite(н:n)"))
#total = 2768 (3.1171171171171173)
rulelist.append(FST.re("$^rewrite(ч:(t͡ʃ))"))
#total = 2275 (2.561936936936937)
rulelist.append(FST.re("$^rewrite(ж:(d͡ʒ))"))
#total = 1995 (2.2466216216216215)
rulelist.append(FST.re("$^rewrite(у:u)"))
#total = 1787 (2.0123873873873874)
rulelist.append(FST.re("$^rewrite(п:p)"))
#total = 1739 (1.9583333333333333)
rulelist.append(FST.re("$^rewrite(л:l)"))
#total = 1561 (1.757882882882883)
rulelist.append(FST.re("$^rewrite(о:o)"))
#total = 1422 (1.6013513513513513)
rulelist.append(FST.re("$^rewrite(ы:ɯ)"))
#total = 1181 (1.329954954954955)
rulelist.append(FST.re("$^rewrite(ш:ʃ)"))
#total = 1106 (1.2454954954954955)
rulelist.append(FST.re("$^rewrite(й:j)"))
#total = 1011 (1.1385135135135136)
rulelist.append(FST.re("$^rewrite(э:e)"))
#total = 966 (1.087837837837838)
rulelist.append(FST.re("$^rewrite(в:v)"))
#total = 960 (1.0810810810810811)
rulelist.append(FST.re("$^rewrite(ң:ŋ)"))
#total = 920 (1.0360360360360361)
rulelist.append(FST.re("$^rewrite(г:ʁ)"))
#total = 888 (1.0)
rulelist.append(FST.re("$^rewrite(х:x)"))
#total = 886 (0.9977477477477478)
rulelist.append(FST.re("$^rewrite(ю:(ju))"))
#total = 877 (0.9876126126126126)
rulelist.append(FST.re("$^rewrite(ф:f)"))
#total = 872 (0.9819819819819819)
rulelist.append(FST.re("$^rewrite(ё:(jo))"))
#total = 862 (0.9707207207207207)

#vowel length
rulelist.append(FST.re("$^rewrite((ɑɑ):(ɑː))"))
#total = 835 (0.9403153153153153)
rulelist.append(FST.re("$^rewrite((uu):(uː))"))
#total = 788 (0.8873873873873874)
rulelist.append(FST.re("$^rewrite((yy):(yː))"))
#total = 753 (0.847972972972973)
rulelist.append(FST.re("$^rewrite((øø):(øː))"))
#total = 742 (0.8355855855855856)
rulelist.append(FST.re("$^rewrite((oo):(oː))"))
#total = 717 (0.8074324324324325)
rulelist.append(FST.re("$^rewrite((ee):(eː))"))
#total = 715 (0.8051801801801802)

#contextual rules
rulelist.append(FST.re(
	"$^rewrite(β:b / (#|$c) _)",
	{'c':kf.sylminus}
))
#total = 591 (0.6655405405405406)
rulelist.append(FST.re("$^rewrite(ʁ:ɡ / # _)"))
#total = 580 (0.6531531531531531)
rulelist.append(FST.re("$^rewrite(ʁ:ɡ / _ i)"))
#total = 569 (0.6407657657657657)
rulelist.append(FST.re("$^rewrite(q:c / _ ø)"))
#total = 565 (0.6362612612612613)
rulelist.append(FST.re("$^rewrite(q:k / _ [eiy])"))
#total = 507 (0.5709459459459459)
rulelist.append(FST.re("$^rewrite(q:k / [eiy] _)"))
#total = 458 (0.5157657657657657)
rulelist.append(FST.re("$^rewrite(β:b / _ #)"))
#total = 457 (0.5146396396396397)
rulelist.append(FST.re("$^rewrite(ʁ:ɡ / [nŋ] _)"))
#total = 453 (0.5101351351351351)

#make rule dictionary
rules = {}
for i in range(len(rulelist)):
	key = 'r' + str(i + 1)
	rules[key] = rulelist[i]

#make the rule string
cs = ['$' + k for k in rules.keys()]
rulestring = ' @ '.join(cs)

#compose all the rules
everything = FST.re(rulestring,rules)

#randomize
random.shuffle(lines)

#fix transcription
fix = FST.re(
	"$^rewrite((dʒ):(d͡ʒ)) @ " +
	"$^rewrite((tʃ):(t͡ʃ))"
)

#go through all items
total = 0
for line in lines:
	word,trans = line.split('\t')
	word = word.lower()
	trans = ''.join(trans.split())
	trans = list(fix.generate(trans))[0]
	#get current output
	output = list(everything.generate(word))[0]
	#measure distance from correct output
	d = editdistance.eval(trans,output)
	total += d
	#display if there are still errors
	if d > 0:
		print(f'{word} -> {output}, ({trans} - {d})')

#mismatches and mismatches divided by number of items
print(f'total = {total} ({total/len(lines)})')

