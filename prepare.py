"""공공데이터포털 20261124 가공식품DB 전용. 공유 문자열을 쓰는 원본을 순서대로 읽습니다."""
import csv
import html
import re
import sys
import zipfile
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def extract(source, target):
    cols = b'B H J N Q R T U W X AD AM AN AO FA FD'.split()
    with zipfile.ZipFile(source) as book, target.open('w', newline='', encoding='utf8') as out:
        xml = book.read('xl/sharedStrings.xml').decode()
        strings = [html.unescape(''.join(re.findall(r'<t[^>]*>(.*?)</t>', s, re.S)))
                   for s in xml.split('<si>')[1:]]
        writer = csv.writer(out)
        rest = b''
        cell = re.compile(rb'<c r="([A-Z]+)\d+"[^>]*t="s"><v>(\d+)')
        with book.open('xl/worksheets/sheet1.xml') as sheet:
            while chunk := sheet.read(4194304):
                *rows, rest = (rest + chunk).split(b'</row>')
                for row in rows:
                    values = dict(cell.findall(row))
                    writer.writerow([strings[int(values[c])] if c in values else '' for c in cols])


def prepare(path):
    d = pd.read_csv(path, low_memory=False)
    assert len(d) == 335177 and d.columns[6] == '단백질(g)'
    d.columns = 'name major rep sub unit kcal protein fat carb sugar salt chol sat trans maker imp'.split()
    d = d[d.imp.eq('N')].copy()
    d['company'] = d.maker.str.strip()
    counts = d.dropna(subset=['major','company']).groupby('company').size()
    firms = counts[counts.ge(10)].drop(['해당없음','없음','미상','-',''], errors='ignore').index
    train, other = train_test_split(firms, test_size=.3, random_state=42)
    valid, test = train_test_split(other, test_size=.5, random_state=42)
    assert [len(train), len(valid), len(test)] == [3838,822,823]
    groups = {'train': train, 'valid': valid, 'test': test}
    d = d[d.unit.eq('100ml') & d.major.eq('유가공품류') &
          d['sub'].isin(['우유','강화우유','유당분해우유','가공유'])].copy()
    f = ['protein','fat','carb','sugar','salt','sat']
    d[f] = d[f].apply(pd.to_numeric, errors='coerce')
    d = d.dropna(subset=f).drop_duplicates(['name','maker','unit'] + f)
    d = d[(d[f]>=0).all(axis=1) & (d.carb+d.fat+d.protein<=103) &
          (d.sugar<=d.carb+1) & (d.sat<=d.fat+1)]
    for key, makers in groups.items():
        rows = d[d.company.isin(makers)]
        print(key, len(rows))
        rows.to_csv(f'data/{key}.csv', index=False)


if __name__ == '__main__':
    Path('data').mkdir(exist_ok=True)
    path = Path('data/source.csv')
    extract(sys.argv[1], path)
    prepare(path)
