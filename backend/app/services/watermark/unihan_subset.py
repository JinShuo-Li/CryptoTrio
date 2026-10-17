"""Pinned Unihan 17.0 subset for the 48 built-in candidate expressions.

Source: https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip
Properties: first kTotalStrokes value (G source) and all kRSUnicode values.
The radical index is a dictionary classification, not full decomposition.

UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.

"""

UNICODE_VERSION = "17.0.0"

CHARACTER_SHAPES: dict[str, tuple[int, tuple[str, ...]]] = {
    '一': (1, ('1',)),
    '与': (3, ('1',)),
    '之': (3, ('4',)),
    '也': (3, ('5',)),
    '以': (4, ('9',)),
    '但': (7, ('9',)),
    '低': (7, ('9',)),
    '体': (7, ('9',)),
    '使': (8, ('9',)),
    '例': (8, ('9',)),
    '促': (9, ('9',)),
    '其': (8, ('12',)),
    '减': (11, ('15',)),
    '别': (7, ('18',)),
    '力': (2, ('19',)),
    '动': (6, ('19',)),
    '升': (4, ('24',)),
    '单': (8, ('24',)),
    '另': (5, ('30',)),
    '同': (6, ('30',)),
    '因': (6, ('31',)),
    '外': (5, ('36',)),
    '如': (6, ('38',)),
    '少': (4, ('42',)),
    '尤': (4, ('43',)),
    '就': (12, ('43',)),
    '常': (11, ('50',)),
    '总': (9, ('61',)),
    '所': (8, ('63',)),
    '换': (10, ('64',)),
    '推': (11, ('64',)),
    '提': (12, ('64',)),
    '效': (10, ('66',)),
    '时': (7, ('72',)),
    '明': (8, ('72',)),
    '是': (9, ('72',)),
    '显': (9, ('72',)),
    '有': (6, ('74',)),
    '来': (7, ('75', '1')),
    '此': (6, ('77',)),
    '比': (4, ('81',)),
    '然': (12, ('86',)),
    '特': (10, ('93',)),
    '用': (5, ('101',)),
    '的': (8, ('106',)),
    '简': (13, ('118',)),
    '而': (6, ('126',)),
    '般': (10, ('137',)),
    '著': (11, ('140',)),
    '言': (7, ('149',)),
    '说': (9, ("149'",)),
    '进': (7, ('162',)),
    '通': (10, ('162',)),
    '采': (8, ('165',)),
    '降': (8, ('170',)),
    '高': (10, ('189',)),
    # Added in the v2 technical-expression expansion.
    '增': (15, ('32.12',)),
    '加': (5, ('19.3',)),
    '添': (11, ('85.8',)),
    '包': (5, ('20.3',)),
    '含': (7, ('30.4',)),
    '括': (9, ('64.6',)),
    '建': (9, ('54.6',)),
    '立': (5, ('117',)),
    '构': (8, ('75.4',)),
    '分': (4, ('18.2',)),
    '析': (8, ('75.4',)),
    '解': (13, ('148.6',)),
    '保': (9, ('9.7',)),
    '存': (6, ('39.3',)),
    '储': (12, ('9.10',)),
    '验': (10, ("187'.7",)),
    '证': (7, ("149'.5",)),
    '校': (10, ('415.11', '415.20')),
    '应': (7, ('53.4',)),
    '运': (7, ('162.4',)),
    '选': (9, ('162.6',)),
    '择': (8, ('64.5',)),
}
