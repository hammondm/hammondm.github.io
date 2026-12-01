from pyfoma import FST
import re

#create one rule
def makerule(a,b,c,d):
	res = "$^rewrite(" + a + ":" + b + " / "
	res += (c + " _ " + d + ")")
	return FST.re(res)

#create list of rules
def makelist(rl):
	rs = {}
	ns = []
	count = 0
	for (a,b,c,d) in rl:
		count += 1
		name = 'r' + str(count)
		ns.append(name)
		rs[name] = makerule(a,b,c,d)
	return rs,ns

#read in data
f = open('uni/est.txt','r')
t = f.read()
f.close()
alllines = t.split('\n')

#winnow to just nouns
lines = []
for line in alllines:
	if re.search('\tN;',line):
		lines.append(line)

#words that take <i> as a theme vowel
iwords = '(' + '|'.join("""haarem
kahjum
kaamel
kaevur
kalkun
jaanuar
ium
juuksur
kalur
kaltsedon
kabel""".split('\n')) + ')'

#words that take <u> as a theme vowel
#( i -> u / k < _ )
uwords = '(' + '|'.join("""kasik
joodik
kaelkirjak
isik
kaksik
imik
kaarik""".split('\n')) + ')'

#get rid of tags at the end
drop = FST.re("$^rewrite(('-'.*):'',longest=True)")

lemlists = [
	["(ne)","s","","#"],
	["(kaas)","(kaan)","#","#"],
	["(ingel)","(ing<e>l<i>)","#","#"],
	["(inimene)","(inimenes)","#","#"],
	["''","(<i>)",iwords,""],
	["''","(<u>)",uwords,""],
	["(jaatav)","(jaatav<a>)","",""],
	["(kaenal)","(kaen<a>l)","",""],
	["(kahvel)","(kahv<e>l<i>)","",""],
	["(kajakas)","(kajaka)","#","#"],
	["(kadakas)","(kadaka)","#","#"],
	["(kaalikas)","(kaalika)","",""],
	["(jääpurikas)","(jääpurika)","",""],
	["(kallis)","(kalli)","","#"],
	["(jäätisemasin)","(jäätisemasin<a>)","",""],
	["(aütlev)","(aütlev<a>)","",""],
	["(jäääär)","(jäääär<e>)","",""],
	["(jumal)","(jumal<a>)","","#"],
	["(jõgi)","(jõge)","",""],
	["(kadakasakslas)","(kadakasakslase)","#","#"],
	["(kaabel)","(kaab<e>l<i>)","",""]
]

#make rules and names for lemmas
lemrules,lemnames = makelist(lemlists)

#make the rule string for lemmas
lemstr = ' @ '.join(['$' + name for name in lemnames])

#compose all the rules for lemmas
lem = FST.re(lemstr,lemrules)

case = "(AT'+'ESS|AT'+'ABL|AT'+'ALL|IN'+'ALL|IN'+'ABL|" + \
       "IN'+'ESS|COM|PRIV|FRML|PRT|TRANS|TERM|ACC|NOM|GEN)"
plstr = "'-' N ';' " + case + " ';' PL"

#all the rules
rulelists = [
	#mark plurals
	["''","(de)","",plstr],
	#mark cases
	["(kallas)","(kalda)","#","'-' N ';' " + case + " ';' SG"],
	["(kallas)","(kalda)","#","'-' N ';' (NOM|ACC) ';' PL"],
	["''","(l)",  "","'-' N ';' AT '+' ESS"],
	["''","(lt)", "","'-' N ';' AT '+' ABL"],
	["''","(le)", "","'-' N ';' AT '+' ALL"],
	["''","(sse)","","'-' N ';' IN '+' ALL"],
	["''","(st)", "","'-' N ';' IN '+' ABL"],
	["''","s",    "","'-' N ';' IN '+' ESS"],
	["''","(ga)", "","'-' N ';' COM"],
	["''","(ta)", "","'-' N ';' PRIV"],
	["''","(na)", "","'-' N ';' FRML"],
	["''","t",    "","'-' N ';' PRT"],
	["''","(ks)", "","'-' N ';' TRANS"],
	["''","(ni)", "","'-' N ';' TERM"],
	#fixes
	#["d","t","[>s]",""],
	["d","t","(kajaka|kalli|>|s)",""],
	["(<.>)","''","","'-' N ';' NOM ';' SG"],
	["(<[ae]>)","''", "","[lr] [^'-']"],
	["[<>]","''","",""],
	["(ite)","(id)","","'-' N ';' (NOM|ACC) ';' PL"],
	["e","''","d","'-' N ';' (NOM|ACC) ';' PL"],
	["(it)","d","(ium|on)","e"],
	["(udet)","(id)","","'-' N ';' PRT ';' PL"],
	["(itet)","(eid)","","'-' N ';' PRT ';' PL"],
	["(det)","e","","'-' N ';' PRT ';' PL"],
	["t","''","(iumi|edoni)","'-' N ';' PRT ';' SG"],
	["''","s","kalli","t? '-' N ';' (PRT|NOM) ';' SG"],
	["(sse)","''","(iumi|edoni)","'-' N ';' IN '+' ALL ';' SG"]
]

#make rules
rules,names = makelist(rulelists)

#add the drop rule
names.append('d')
rules['d'] = drop

#make the rule string
s = ' @ '.join(['$' + name for name in names])

#compose all the rules
everything = FST.re(s,rules)

#go through all the lines
items = 0
success = 0
for line in lines[:3000]:
	items += 1
	lemma,target,tags = line.split('\t')
	in1 = list(lem.generate(lemma))[0]
	inp = in1 + '-' + tags
	outp = list(everything.generate(inp))[0]
	if outp == target:
		success += 1
	else:
		print(f'{inp}: {outp}/{target}')

print(success/items)

