import re
from pyfoma import FST

#all <te> suffixes
tagset = {
	'N;TRANS;PL':'teks',
	'N;IN+ESS;PL':'tes',
	'N;IN+ABL;PL':'test',
	'N;TERM;PL':'teni',
	'N;GEN;PL':'te',
	'N;FRML;PL':'tena',
	'N;AT+ALL;PL':'tele',
	'N;PRIV;PL':'teta',
	'N;COM;PL':'tega',
	'N;AT+ESS;PL':'tel',
	'N;IN+ALL;PL':'tesse',
	'N;AT+ABL;PL':'telt'
}

#read in the data
f = open('uni/est.txt','r')
t = f.read()
f.close()
lines = t.split('\n')

#get just the nouns
nouns = []
for line in lines:
	if re.search('\tN',line):
		nouns.append(line)

#all letters
letstr = "u,h,j,t,p,i,r,d,õ,f,ž,n,v,m,ü,ö,o,l,s,k,ä,b,š,g,e,a"
lets = '(' + '|'.join(letstr.split(',')) + ')'
letter = FST.re(lets)

#vowels
v = FST.re("(a|e|i|o|u|ö|õ|ü|ä)")

#consonants
c = FST.re("$l - $v",{'l':letter,'v':v})

#all rules
rules = FST.re(
	"$^rewrite(t:d / $v $v _ e) @"
	"$^rewrite(t:d / # $c* $v $c $v _ e) @"
	"$^rewrite(t:d / [lrnm] _ e)",
	{'v':v,'c':c}
)

total = 0
success = 0
for noun in nouns:
	lemma,form,tag = noun.split('\t')
	#only suffixes with <te>
	if tag in tagset:
		sfx = tagset[tag]
		#exclude suppletive forms
		if re.search("[td]" + sfx[1:] + "$",form):
			total += 1
			sfxlength = len(sfx)
			inp = form[:-sfxlength] + sfx
			outp = list(rules.generate(inp))[0]
			if outp == form:
				success += 1
			else:
				print(f'{inp} -> {outp} ({form})')

print(f'{success}/{total} ({success/total:.2f})')

