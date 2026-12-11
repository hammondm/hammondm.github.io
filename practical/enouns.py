from pyfoma import FST
import re

#file in unimorph format
filename = 'uni/est.txt'

#get all the tags from a phrase
def gettags(x):
	res = set()
	words = x.split()
	for word in words:
		tags = re.sub('^[^;]*','',word)
		tags = tags.split(';')
		for tag in tags:
			if len(tag) > 0: res.add(tag)
	return res

#read in data
f = open(filename,'r')
t = f.read()
f.close()
lines = t.split('\n')

nouns = []
for line in lines:
	if re.search('\tN',line):
		nouns.append(line)

stem = FST.re("haarem|habe|hafnium|hai|haridus|" + \
				"harjutus|haruldus|hassium|" + \
				"heinakuu|helilooja|helmekuu|" + \
				"hiinlane|hiir|hispaanlane|" + \
				"hobune|hoidja|holmium|hommik|" + \
				"hõbe|hõbemedal")

sgpl = FST.re(
	"('SG':''|'PL':([td]e))"
)

gen = FST.re(
	"(; N ; 'GEN' ;):(''|me) $sgpl",
	{'sgpl':sgpl}
)

atabl = FST.re(
	"(; N ; 'AT+ABL' ;):(me|'') $sgpl '':(lt)",
	{'sgpl':sgpl}
)

inall = FST.re(
	"(; N ; 'IN+ALL' ;):(me|'') $sgpl '':(sse|i|de)",
	{'sgpl':sgpl}
)

iness = FST.re(
	"(; N ; 'IN+ESS' ;):(me|'') $sgpl '':s",
	{'sgpl':sgpl}
)

atess = FST.re(
	"(; N ; 'AT+ESS' ;):(me|'') $sgpl '':l",
	{'sgpl':sgpl}
)

com = FST.re(
	"(; N ; 'COM' ;):(me|'') $sgpl '':(ga)",
	{'sgpl':sgpl}
)

frml = FST.re(
	"(; N ; 'FRML' ;):(me|'') $sgpl '':(na)",
	{'sgpl':sgpl}
)

priv = FST.re(
	"(; N ; 'PRIV' ;):(me|'') $sgpl '':(ta)",
	{'sgpl':sgpl}
)

atall = FST.re(
	"(; N ; 'AT+ALL' ;):(me|'') $sgpl '':(le)",
	{'sgpl':sgpl}
)

inabl = FST.re(
	"(; N ; 'IN+ABL' ;):(me|'') $sgpl '':(st)",
	{'sgpl':sgpl}
)

trans = FST.re(
	"(; N ; 'TRANS' ;):(me|'') $sgpl '':(ks)",
	{'sgpl':sgpl}
)

term = FST.re(
	"(; N ; 'TERM' ;):(me|'') $sgpl '':(ni)",
	{'sgpl':sgpl}
)

nom = FST.re(
	"(; N ; ('NOM'|'ACC') ;):(me|'') ('SG':''|'PL':d)"
)

prt = FST.re(
	"(; N ; 'PRT' ;):'' ('SG':(d|t|i)|'PL':(sid|''|meid|id))"
)

sss = FST.re(
	"$^rewrite((uui):(ui)) @ " +
	"$^rewrite((ne):s / _ [^#]) @ " +
	"$^rewrite((hõbe):(hõbed) / _ [^#m]) @ " +
	"$^rewrite((sss):(ss))"
)

#everything
phrase = FST.re(
	"($stem ('':[aeiou])? ($gen|$atabl|$inall|" +
	"$iness|$atess|$com|$frml|$priv|$atall|" +
	"$inabl|$trans|$term|$nom|$prt)) @ " +
	"$sss",
	{'stem':stem,'sss':sss,'gen':gen,'atabl':atabl,
	'inall':inall,'iness':iness,'atess':atess,
	'com':com,'frml':frml,'priv':priv,'atall':atall,
	'inabl':inabl,'trans':trans,'term':term,
	'nom':nom,'prt':prt}
)

total = 0
good = 0
for line in nouns[:600]:
	total += 1
	lemma,form,tags = line.split('\t')
	print(line)
	itags = set(tags.split(';'))
	res = list(phrase.analyze(form))
	for frm in res:
		otags = gettags(frm)
		if itags == otags:
			print(f'\t\t{frm} ({len(res)})')
			good += 1
			break

print(f'{good}/{total} = {good/total:.2f}')

