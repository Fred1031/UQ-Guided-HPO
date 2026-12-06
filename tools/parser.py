''' Extract data from file by the special keyword '''

import re


class DataExtractor(object):
	''' DataExtrator class '''

	def __init__(self, infile, keyword, outfile):
		'''
		infile: input log file
		keyword: keyword that precedes the target data
		outfile: output file
		'''

		self.infile = infile
		self.keyword = keyword
		self.outfile = outfile

	def data_after_keyword(self):
		''' Extract data from infile after the keyword. '''

		try:
			data = []
			patt = r'%s : \[(.+?)\]' % self.keyword  # regular expression for the list after the keyword
			cnt = 0
			with open(self.infile, 'r') as fi:
				with open(self.outfile, 'w') as fo:
					for eachLine in fi:
						s = re.findall(patt, eachLine)

						if len(s) > 0:

							list_result = s[0].split(', ')

							if len(list_result) < 33 :
								continue

							for i in list_result:
								if int(i) < 10:
									fo.write(str(int(i) - 3) + ' ')
								else:
									fo.write(str(int(i) - 6) + ' ')
							fo.write('\n')
							data.append((str(s)))
			return data
		except IOError:
			print(
				"Open file [%s] or [%s] failed!" % (self.infile, self.outfile))
			return False


def main():
	''' Main function '''

	infile = 'log.txt'
	keyword = 'result for this ratio'
	outfile = 'parse_out.txt'

	extractor = DataExtractor(infile, keyword, outfile)
	ret = extractor.data_after_keyword()
	if ret:
		print("Export data from file[%s] after keyword[%s] successed!" % (
			infile, keyword))
	else:
		print("Export data from file[%s] after keyword[%s] failed!" % (
			infile, keyword))


if __name__ == '__main__':
	main()
