# -*- coding: utf-8 -*-

import re
import dotwiz
import numpy as np
from abc import ABC
import torch.nn as nn
import torch, math, numpy
from pypinyin import pinyin
import soundfile, pyloudnorm
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.nn import Linear, Tanh, Sequential
from dragonmapper.transcriptions import pinyin_to_ipa



# partly derived from an open-source resource provided by Papercup Technologies Limited
# Resource-Author: Marlene Staib
# Modified by Florian Lux, 2021
# Further modified by Florian Lux, 2022

"""
All phonemes in the IPA standard are supported.

zero-width characters are generally not supported, as
well as some other modifiers. Tone, stress and
lengthening are represented with placeholder dimensions,
however they need to be set manually, this conversion
from phonemes to features works on a character by
character basis. In a few cases, the place of
articulation is approximated because only one phoneme
had such a combination, which does not warrant a new
dimension.
"""

iso_code_ids = {
      "aaa": 1,
      "aab": 2,
      "aac": 3,
      "aad": 4,
      "aae": 5,
      "aaf": 6,
      "aag": 7,
      "aah": 8,
      "aai": 9,
      "aak": 10,
      "aal": 11,
      "aan": 12,
      "aao": 13,
      "aap": 14,
      "aaq": 15,
      "aar": 16,
      "aas": 17,
      "aat": 18,
      "aau": 19,
      "aaw": 20,
      "aax": 21,
      "aaz": 22,
      "aba": 23,
      "abb": 24,
      "abc": 25,
      "abd": 26,
      "abe": 27,
      "abf": 28,
      "abg": 29,
      "abh": 30,
      "abi": 31,
      "abj": 32,
      "abk": 33,
      "abl": 34,
      "abm": 35,
      "abn": 36,
      "abo": 37,
      "abp": 38,
      "abq": 39,
      "abr": 40,
      "abs": 41,
      "abt": 42,
      "abu": 43,
      "abv": 44,
      "abw": 45,
      "abx": 46,
      "aby": 47,
      "abz": 48,
      "aca": 49,
      "acd": 50,
      "ace": 51,
      "acf": 52,
      "ach": 53,
      "aci": 54,
      "ack": 55,
      "acl": 56,
      "acm": 57,
      "acn": 58,
      "acp": 59,
      "acq": 60,
      "acr": 61,
      "acs": 62,
      "act": 63,
      "acu": 64,
      "acv": 65,
      "acw": 66,
      "acx": 67,
      "acy": 68,
      "acz": 69,
      "ada": 70,
      "add": 71,
      "ade": 72,
      "adf": 73,
      "adg": 74,
      "adh": 75,
      "adi": 76,
      "adj": 77,
      "adl": 78,
      "adn": 79,
      "ado": 80,
      "adq": 81,
      "adr": 82,
      "adt": 83,
      "adw": 84,
      "adx": 85,
      "ady": 86,
      "adz": 87,
      "aea": 88,
      "aeb": 89,
      "aec": 90,
      "aee": 91,
      "aek": 92,
      "ael": 93,
      "aem": 94,
      "aeq": 95,
      "aer": 96,
      "aes": 97,
      "aeu": 98,
      "aew": 99,
      "aey": 100,
      "aez": 101,
      "afb": 102,
      "afd": 103,
      "afe": 104,
      "afi": 105,
      "afk": 106,
      "afn": 107,
      "afo": 108,
      "afp": 109,
      "afr": 110,
      "afs": 111,
      "aft": 112,
      "afu": 113,
      "afz": 114,
      "agb": 115,
      "agc": 116,
      "agd": 117,
      "age": 118,
      "agf": 119,
      "agg": 120,
      "agh": 121,
      "agj": 122,
      "agk": 123,
      "agl": 124,
      "agm": 125,
      "agn": 126,
      "ago": 127,
      "agq": 128,
      "agr": 129,
      "ags": 130,
      "agt": 131,
      "agu": 132,
      "agv": 133,
      "agw": 134,
      "agx": 135,
      "agy": 136,
      "agz": 137,
      "aha": 138,
      "ahb": 139,
      "ahg": 140,
      "ahh": 141,
      "ahi": 142,
      "ahk": 143,
      "ahl": 144,
      "ahm": 145,
      "ahn": 146,
      "aho": 147,
      "ahp": 148,
      "ahs": 149,
      "aht": 150,
      "aia": 151,
      "aib": 152,
      "aic": 153,
      "aid": 154,
      "aie": 155,
      "aif": 156,
      "aig": 157,
      "aih": 158,
      "aii": 159,
      "aij": 160,
      "aik": 161,
      "ail": 162,
      "aim": 163,
      "ain": 164,
      "aio": 165,
      "aip": 166,
      "aiq": 167,
      "air": 168,
      "ait": 169,
      "aiw": 170,
      "aix": 171,
      "aiy": 172,
      "aja": 173,
      "ajg": 174,
      "aji": 175,
      "ajn": 176,
      "ajp": 177,
      "ajt": 178,
      "aju": 179,
      "ajw": 180,
      "ajz": 181,
      "aka": 182,
      "akb": 183,
      "akc": 184,
      "akd": 185,
      "ake": 186,
      "akf": 187,
      "akg": 188,
      "akh": 189,
      "aki": 190,
      "akj": 191,
      "akk": 192,
      "akl": 193,
      "akm": 194,
      "ako": 195,
      "akp": 196,
      "akq": 197,
      "akr": 198,
      "aks": 199,
      "akt": 200,
      "aku": 201,
      "akv": 202,
      "akw": 203,
      "akx": 204,
      "aky": 205,
      "akz": 206,
      "ala": 207,
      "alc": 208,
      "ald": 209,
      "ale": 210,
      "alf": 211,
      "alh": 212,
      "ali": 213,
      "alj": 214,
      "alk": 215,
      "all": 216,
      "alm": 217,
      "aln": 218,
      "alo": 219,
      "alp": 220,
      "alq": 221,
      "alr": 222,
      "als": 223,
      "alt": 224,
      "alu": 225,
      "alw": 226,
      "alx": 227,
      "aly": 228,
      "alz": 229,
      "ama": 230,
      "amb": 231,
      "amc": 232,
      "ame": 233,
      "amf": 234,
      "amg": 235,
      "amh": 236,
      "ami": 237,
      "amj": 238,
      "amk": 239,
      "aml": 240,
      "amm": 241,
      "amn": 242,
      "amo": 243,
      "amp": 244,
      "amq": 245,
      "amr": 246,
      "ams": 247,
      "amt": 248,
      "amu": 249,
      "amv": 250,
      "amw": 251,
      "amx": 252,
      "amy": 253,
      "amz": 254,
      "ana": 255,
      "anb": 256,
      "anc": 257,
      "and": 258,
      "ane": 259,
      "anf": 260,
      "ang": 261,
      "anh": 262,
      "ani": 263,
      "anj": 264,
      "ank": 265,
      "anl": 266,
      "anm": 267,
      "ann": 268,
      "ano": 269,
      "anp": 270,
      "anq": 271,
      "anr": 272,
      "ans": 273,
      "ant": 274,
      "anu": 275,
      "anv": 276,
      "anw": 277,
      "anx": 278,
      "any": 279,
      "anz": 280,
      "aoa": 281,
      "aob": 282,
      "aoc": 283,
      "aod": 284,
      "aoe": 285,
      "aof": 286,
      "aog": 287,
      "aoi": 288,
      "aoj": 289,
      "aok": 290,
      "aol": 291,
      "aom": 292,
      "aon": 293,
      "aor": 294,
      "aos": 295,
      "aot": 296,
      "aou": 297,
      "aox": 298,
      "aoz": 299,
      "apb": 300,
      "apc": 301,
      "apd": 302,
      "ape": 303,
      "apf": 304,
      "apg": 305,
      "aph": 306,
      "api": 307,
      "apj": 308,
      "apk": 309,
      "apl": 310,
      "apm": 311,
      "apn": 312,
      "apo": 313,
      "app": 314,
      "apq": 315,
      "apr": 316,
      "aps": 317,
      "apt": 318,
      "apu": 319,
      "apw": 320,
      "apx": 321,
      "apy": 322,
      "apz": 323,
      "aqc": 324,
      "aqd": 325,
      "aqg": 326,
      "aqk": 327,
      "aqm": 328,
      "aqn": 329,
      "aqp": 330,
      "aqr": 331,
      "aqt": 332,
      "aqz": 333,
      "arb": 334,
      "arc": 335,
      "ard": 336,
      "are": 337,
      "arg": 338,
      "arh": 339,
      "ari": 340,
      "arj": 341,
      "ark": 342,
      "arl": 343,
      "arn": 344,
      "aro": 345,
      "arp": 346,
      "arq": 347,
      "arr": 348,
      "ars": 349,
      "aru": 350,
      "arv": 351,
      "arw": 352,
      "arx": 353,
      "ary": 354,
      "arz": 355,
      "asa": 356,
      "asb": 357,
      "asc": 358,
      "asg": 359,
      "ash": 360,
      "asi": 361,
      "asj": 362,
      "ask": 363,
      "asl": 364,
      "asm": 365,
      "asn": 366,
      "aso": 367,
      "asr": 368,
      "ass": 369,
      "ast": 370,
      "asu": 371,
      "asv": 372,
      "asx": 373,
      "asy": 374,
      "asz": 375,
      "ata": 376,
      "atb": 377,
      "atc": 378,
      "atd": 379,
      "ate": 380,
      "atg": 381,
      "ati": 382,
      "atj": 383,
      "atk": 384,
      "atl": 385,
      "atm": 386,
      "atn": 387,
      "ato": 388,
      "atp": 389,
      "atq": 390,
      "atr": 391,
      "ats": 392,
      "att": 393,
      "atu": 394,
      "atv": 395,
      "atw": 396,
      "atx": 397,
      "aty": 398,
      "atz": 399,
      "aua": 400,
      "aub": 401,
      "auc": 402,
      "aud": 403,
      "aug": 404,
      "auh": 405,
      "aui": 406,
      "auj": 407,
      "auk": 408,
      "aul": 409,
      "aum": 410,
      "aun": 411,
      "auo": 412,
      "aup": 413,
      "auq": 414,
      "aur": 415,
      "aut": 416,
      "auu": 417,
      "auw": 418,
      "aux": 419,
      "auy": 420,
      "auz": 421,
      "ava": 422,
      "avb": 423,
      "avd": 424,
      "ave": 425,
      "avi": 426,
      "avl": 427,
      "avm": 428,
      "avn": 429,
      "avs": 430,
      "avt": 431,
      "avu": 432,
      "avv": 433,
      "awa": 434,
      "awb": 435,
      "awc": 436,
      "awe": 437,
      "awg": 438,
      "awh": 439,
      "awi": 440,
      "awk": 441,
      "awm": 442,
      "awn": 443,
      "awo": 444,
      "awr": 445,
      "aws": 446,
      "awt": 447,
      "awu": 448,
      "awv": 449,
      "aww": 450,
      "awx": 451,
      "awy": 452,
      "axb": 453,
      "axg": 454,
      "axk": 455,
      "axl": 456,
      "axx": 457,
      "aya": 458,
      "ayb": 459,
      "ayc": 460,
      "ayd": 461,
      "aye": 462,
      "ayg": 463,
      "ayh": 464,
      "ayi": 465,
      "ayk": 466,
      "ayl": 467,
      "ayn": 468,
      "ayo": 469,
      "ayp": 470,
      "ayq": 471,
      "ayr": 472,
      "ayt": 473,
      "ayu": 474,
      "ayz": 475,
      "aza": 476,
      "azb": 477,
      "azd": 478,
      "azg": 479,
      "azj": 480,
      "azm": 481,
      "azn": 482,
      "azo": 483,
      "azt": 484,
      "azz": 485,
      "baa": 486,
      "bab": 487,
      "bac": 488,
      "bae": 489,
      "baf": 490,
      "bag": 491,
      "bah": 492,
      "baj": 493,
      "bak": 494,
      "bam": 495,
      "ban": 496,
      "bao": 497,
      "bap": 498,
      "bar": 499,
      "bas": 500,
      "bau": 501,
      "bav": 502,
      "baw": 503,
      "bax": 504,
      "bay": 505,
      "bba": 506,
      "bbb": 507,
      "bbc": 508,
      "bbd": 509,
      "bbe": 510,
      "bbf": 511,
      "bbg": 512,
      "bbh": 513,
      "bbi": 514,
      "bbj": 515,
      "bbk": 516,
      "bbl": 517,
      "bbm": 518,
      "bbn": 519,
      "bbo": 520,
      "bbp": 521,
      "bbq": 522,
      "bbr": 523,
      "bbs": 524,
      "bbt": 525,
      "bbu": 526,
      "bbv": 527,
      "bbw": 528,
      "bby": 529,
      "bca": 530,
      "bcc": 531,
      "bcd": 532,
      "bce": 533,
      "bcf": 534,
      "bcg": 535,
      "bch": 536,
      "bci": 537,
      "bcj": 538,
      "bck": 539,
      "bcl": 540,
      "bcm": 541,
      "bcn": 542,
      "bco": 543,
      "bcp": 544,
      "bcq": 545,
      "bcr": 546,
      "bcs": 547,
      "bct": 548,
      "bcu": 549,
      "bcv": 550,
      "bcw": 551,
      "bcy": 552,
      "bcz": 553,
      "bda": 554,
      "bdb": 555,
      "bdc": 556,
      "bdd": 557,
      "bde": 558,
      "bdf": 559,
      "bdg": 560,
      "bdh": 561,
      "bdi": 562,
      "bdj": 563,
      "bdk": 564,
      "bdl": 565,
      "bdm": 566,
      "bdn": 567,
      "bdo": 568,
      "bdp": 569,
      "bdq": 570,
      "bdr": 571,
      "bds": 572,
      "bdt": 573,
      "bdu": 574,
      "bdv": 575,
      "bdw": 576,
      "bdx": 577,
      "bdy": 578,
      "bea": 579,
      "beb": 580,
      "bec": 581,
      "bed": 582,
      "bee": 583,
      "bef": 584,
      "beg": 585,
      "beh": 586,
      "bei": 587,
      "bej": 588,
      "bek": 589,
      "bel": 590,
      "bem": 591,
      "ben": 592,
      "beo": 593,
      "bep": 594,
      "beq": 595,
      "bes": 596,
      "bet": 597,
      "beu": 598,
      "bev": 599,
      "bew": 600,
      "bex": 601,
      "bey": 602,
      "bez": 603,
      "bfa": 604,
      "bfb": 605,
      "bfc": 606,
      "bfd": 607,
      "bfe": 608,
      "bff": 609,
      "bfg": 610,
      "bfh": 611,
      "bfj": 612,
      "bfl": 613,
      "bfm": 614,
      "bfn": 615,
      "bfo": 616,
      "bfp": 617,
      "bfq": 618,
      "bfs": 619,
      "bft": 620,
      "bfu": 621,
      "bfw": 622,
      "bfx": 623,
      "bfy": 624,
      "bfz": 625,
      "bga": 626,
      "bgb": 627,
      "bgc": 628,
      "bgd": 629,
      "bge": 630,
      "bgf": 631,
      "bgg": 632,
      "bgi": 633,
      "bgj": 634,
      "bgk": 635,
      "bgl": 636,
      "bgn": 637,
      "bgo": 638,
      "bgp": 639,
      "bgq": 640,
      "bgr": 641,
      "bgs": 642,
      "bgt": 643,
      "bgu": 644,
      "bgv": 645,
      "bgw": 646,
      "bgx": 647,
      "bgy": 648,
      "bgz": 649,
      "bha": 650,
      "bhb": 651,
      "bhc": 652,
      "bhd": 653,
      "bhe": 654,
      "bhf": 655,
      "bhg": 656,
      "bhh": 657,
      "bhi": 658,
      "bhj": 659,
      "bhl": 660,
      "bhm": 661,
      "bhn": 662,
      "bho": 663,
      "bhp": 664,
      "bhq": 665,
      "bhr": 666,
      "bhs": 667,
      "bht": 668,
      "bhu": 669,
      "bhv": 670,
      "bhw": 671,
      "bhy": 672,
      "bhz": 673,
      "bia": 674,
      "bib": 675,
      "bid": 676,
      "bie": 677,
      "bif": 678,
      "big": 679,
      "bil": 680,
      "bim": 681,
      "bin": 682,
      "bio": 683,
      "bip": 684,
      "biq": 685,
      "bir": 686,
      "bis": 687,
      "bit": 688,
      "biu": 689,
      "biv": 690,
      "biw": 691,
      "bix": 692,
      "biy": 693,
      "biz": 694,
      "bja": 695,
      "bjb": 696,
      "bjc": 697,
      "bje": 698,
      "bjf": 699,
      "bjg": 700,
      "bjh": 701,
      "bji": 702,
      "bjj": 703,
      "bjk": 704,
      "bjl": 705,
      "bjm": 706,
      "bjn": 707,
      "bjo": 708,
      "bjr": 709,
      "bjs": 710,
      "bjt": 711,
      "bju": 712,
      "bjv": 713,
      "bjw": 714,
      "bjx": 715,
      "bjy": 716,
      "bjz": 717,
      "bka": 718,
      "bkc": 719,
      "bkd": 720,
      "bkf": 721,
      "bkh": 722,
      "bki": 723,
      "bkj": 724,
      "bkk": 725,
      "bkl": 726,
      "bkm": 727,
      "bkn": 728,
      "bko": 729,
      "bkp": 730,
      "bkq": 731,
      "bkr": 732,
      "bks": 733,
      "bkt": 734,
      "bku": 735,
      "bkv": 736,
      "bkw": 737,
      "bkx": 738,
      "bky": 739,
      "bkz": 740,
      "bla": 741,
      "blb": 742,
      "blc": 743,
      "bld": 744,
      "ble": 745,
      "blf": 746,
      "blh": 747,
      "bli": 748,
      "blj": 749,
      "blk": 750,
      "bll": 751,
      "blm": 752,
      "bln": 753,
      "blo": 754,
      "blp": 755,
      "blq": 756,
      "blr": 757,
      "bls": 758,
      "blt": 759,
      "blv": 760,
      "blw": 761,
      "blx": 762,
      "bly": 763,
      "blz": 764,
      "bma": 765,
      "bmb": 766,
      "bmc": 767,
      "bmd": 768,
      "bme": 769,
      "bmf": 770,
      "bmg": 771,
      "bmh": 772,
      "bmi": 773,
      "bmj": 774,
      "bmk": 775,
      "bml": 776,
      "bmm": 777,
      "bmn": 778,
      "bmo": 779,
      "bmp": 780,
      "bmq": 781,
      "bmr": 782,
      "bms": 783,
      "bmt": 784,
      "bmu": 785,
      "bmv": 786,
      "bmw": 787,
      "bmx": 788,
      "bmz": 789,
      "bna": 790,
      "bnb": 791,
      "bnc": 792,
      "bnd": 793,
      "bne": 794,
      "bnf": 795,
      "bng": 796,
      "bni": 797,
      "bnj": 798,
      "bnk": 799,
      "bnl": 800,
      "bnm": 801,
      "bnn": 802,
      "bno": 803,
      "bnp": 804,
      "bnq": 805,
      "bnr": 806,
      "bns": 807,
      "bnu": 808,
      "bnv": 809,
      "bnw": 810,
      "bnx": 811,
      "bny": 812,
      "bnz": 813,
      "boa": 814,
      "bob": 815,
      "bod": 816,
      "boe": 817,
      "bof": 818,
      "boh": 819,
      "boi": 820,
      "boj": 821,
      "bok": 822,
      "bol": 823,
      "bom": 824,
      "bon": 825,
      "boo": 826,
      "bop": 827,
      "boq": 828,
      "bor": 829,
      "bos": 830,
      "bot": 831,
      "bou": 832,
      "bov": 833,
      "bow": 834,
      "box": 835,
      "boy": 836,
      "boz": 837,
      "bpa": 838,
      "bpd": 839,
      "bpe": 840,
      "bpg": 841,
      "bph": 842,
      "bpi": 843,
      "bpj": 844,
      "bpk": 845,
      "bpm": 846,
      "bpn": 847,
      "bpp": 848,
      "bpq": 849,
      "bpr": 850,
      "bps": 851,
      "bpt": 852,
      "bpu": 853,
      "bpv": 854,
      "bpw": 855,
      "bpx": 856,
      "bpy": 857,
      "bpz": 858,
      "bqa": 859,
      "bqb": 860,
      "bqc": 861,
      "bqd": 862,
      "bqg": 863,
      "bqh": 864,
      "bqi": 865,
      "bqj": 866,
      "bqk": 867,
      "bql": 868,
      "bqm": 869,
      "bqo": 870,
      "bqp": 871,
      "bqq": 872,
      "bqr": 873,
      "bqs": 874,
      "bqt": 875,
      "bqu": 876,
      "bqv": 877,
      "bqw": 878,
      "bqx": 879,
      "bqz": 880,
      "bra": 881,
      "brb": 882,
      "brc": 883,
      "brd": 884,
      "bre": 885,
      "brf": 886,
      "brg": 887,
      "brh": 888,
      "bri": 889,
      "brj": 890,
      "brk": 891,
      "brl": 892,
      "brm": 893,
      "brn": 894,
      "bro": 895,
      "brp": 896,
      "brq": 897,
      "brr": 898,
      "brs": 899,
      "brt": 900,
      "bru": 901,
      "brv": 902,
      "brw": 903,
      "brx": 904,
      "bry": 905,
      "brz": 906,
      "bsa": 907,
      "bsb": 908,
      "bsc": 909,
      "bse": 910,
      "bsf": 911,
      "bsg": 912,
      "bsh": 913,
      "bsi": 914,
      "bsj": 915,
      "bsk": 916,
      "bsl": 917,
      "bsm": 918,
      "bsn": 919,
      "bsp": 920,
      "bsq": 921,
      "bsr": 922,
      "bss": 923,
      "bst": 924,
      "bsu": 925,
      "bsw": 926,
      "bsx": 927,
      "bsy": 928,
      "bta": 929,
      "btc": 930,
      "btd": 931,
      "bte": 932,
      "btf": 933,
      "btg": 934,
      "bth": 935,
      "bti": 936,
      "btj": 937,
      "btm": 938,
      "btn": 939,
      "bto": 940,
      "btp": 941,
      "btq": 942,
      "btr": 943,
      "bts": 944,
      "btt": 945,
      "btu": 946,
      "btv": 947,
      "btw": 948,
      "btx": 949,
      "bty": 950,
      "btz": 951,
      "bub": 952,
      "buc": 953,
      "bud": 954,
      "bue": 955,
      "buf": 956,
      "bug": 957,
      "buh": 958,
      "bui": 959,
      "buj": 960,
      "buk": 961,
      "bul": 962,
      "bum": 963,
      "bun": 964,
      "buo": 965,
      "bup": 966,
      "buq": 967,
      "bus": 968,
      "but": 969,
      "buu": 970,
      "buv": 971,
      "buw": 972,
      "bux": 973,
      "buy": 974,
      "buz": 975,
      "bva": 976,
      "bvb": 977,
      "bvc": 978,
      "bvd": 979,
      "bve": 980,
      "bvf": 981,
      "bvg": 982,
      "bvh": 983,
      "bvi": 984,
      "bvj": 985,
      "bvk": 986,
      "bvm": 987,
      "bvn": 988,
      "bvo": 989,
      "bvq": 990,
      "bvr": 991,
      "bvt": 992,
      "bvu": 993,
      "bvv": 994,
      "bvw": 995,
      "bvx": 996,
      "bvy": 997,
      "bvz": 998,
      "bwa": 999,
      "bwb": 1000,
      "bwc": 1001,
      "bwd": 1002,
      "bwe": 1003,
      "bwf": 1004,
      "bwg": 1005,
      "bwh": 1006,
      "bwi": 1007,
      "bwj": 1008,
      "bwk": 1009,
      "bwl": 1010,
      "bwm": 1011,
      "bwn": 1012,
      "bwo": 1013,
      "bwp": 1014,
      "bwq": 1015,
      "bwr": 1016,
      "bws": 1017,
      "bwt": 1018,
      "bwu": 1019,
      "bww": 1020,
      "bwx": 1021,
      "bwy": 1022,
      "bwz": 1023,
      "bxa": 1024,
      "bxb": 1025,
      "bxc": 1026,
      "bxd": 1027,
      "bxe": 1028,
      "bxf": 1029,
      "bxg": 1030,
      "bxh": 1031,
      "bxi": 1032,
      "bxj": 1033,
      "bxk": 1034,
      "bxl": 1035,
      "bxm": 1036,
      "bxn": 1037,
      "bxp": 1038,
      "bxq": 1039,
      "bxr": 1040,
      "bxs": 1041,
      "bxu": 1042,
      "bxv": 1043,
      "bxw": 1044,
      "bxz": 1045,
      "bya": 1046,
      "byb": 1047,
      "byc": 1048,
      "byd": 1049,
      "bye": 1050,
      "byf": 1051,
      "byg": 1052,
      "byh": 1053,
      "byi": 1054,
      "byj": 1055,
      "byk": 1056,
      "byl": 1057,
      "bym": 1058,
      "byn": 1059,
      "byo": 1060,
      "byp": 1061,
      "byq": 1062,
      "byr": 1063,
      "bys": 1064,
      "byt": 1065,
      "byv": 1066,
      "byw": 1067,
      "byx": 1068,
      "byz": 1069,
      "bza": 1070,
      "bzb": 1071,
      "bzc": 1072,
      "bzd": 1073,
      "bze": 1074,
      "bzf": 1075,
      "bzg": 1076,
      "bzh": 1077,
      "bzi": 1078,
      "bzj": 1079,
      "bzk": 1080,
      "bzl": 1081,
      "bzm": 1082,
      "bzn": 1083,
      "bzo": 1084,
      "bzp": 1085,
      "bzq": 1086,
      "bzr": 1087,
      "bzu": 1088,
      "bzv": 1089,
      "bzw": 1090,
      "bzx": 1091,
      "bzy": 1092,
      "bzz": 1093,
      "caa": 1094,
      "cab": 1095,
      "cac": 1096,
      "cad": 1097,
      "cae": 1098,
      "caf": 1099,
      "cag": 1100,
      "cah": 1101,
      "caj": 1102,
      "cak": 1103,
      "cal": 1104,
      "cam": 1105,
      "can": 1106,
      "cao": 1107,
      "cap": 1108,
      "caq": 1109,
      "car": 1110,
      "cas": 1111,
      "cat": 1112,
      "cav": 1113,
      "cax": 1114,
      "cay": 1115,
      "caz": 1116,
      "cbb": 1117,
      "cbc": 1118,
      "cbd": 1119,
      "cbg": 1120,
      "cbi": 1121,
      "cbj": 1122,
      "cbk": 1123,
      "cbl": 1124,
      "cbn": 1125,
      "cbo": 1126,
      "cbq": 1127,
      "cbr": 1128,
      "cbs": 1129,
      "cbt": 1130,
      "cbu": 1131,
      "cbv": 1132,
      "cbw": 1133,
      "ccc": 1134,
      "ccd": 1135,
      "cce": 1136,
      "ccg": 1137,
      "cch": 1138,
      "ccj": 1139,
      "ccl": 1140,
      "ccm": 1141,
      "cco": 1142,
      "ccp": 1143,
      "ccr": 1144,
      "cda": 1145,
      "cde": 1146,
      "cdf": 1147,
      "cdh": 1148,
      "cdi": 1149,
      "cdj": 1150,
      "cdm": 1151,
      "cdn": 1152,
      "cdo": 1153,
      "cdr": 1154,
      "cdy": 1155,
      "cdz": 1156,
      "cea": 1157,
      "ceb": 1158,
      "ceg": 1159,
      "cek": 1160,
      "cen": 1161,
      "ces": 1162,
      "cet": 1163,
      "cfa": 1164,
      "cfd": 1165,
      "cfg": 1166,
      "cfm": 1167,
      "cga": 1168,
      "cgc": 1169,
      "cgg": 1170,
      "cgk": 1171,
      "cha": 1172,
      "chb": 1173,
      "chc": 1174,
      "chd": 1175,
      "che": 1176,
      "chf": 1177,
      "chg": 1178,
      "chh": 1179,
      "chj": 1180,
      "chk": 1181,
      "chl": 1182,
      "chn": 1183,
      "cho": 1184,
      "chp": 1185,
      "chq": 1186,
      "chr": 1187,
      "cht": 1188,
      "chu": 1189,
      "chv": 1190,
      "chw": 1191,
      "chx": 1192,
      "chy": 1193,
      "chz": 1194,
      "cia": 1195,
      "cib": 1196,
      "cic": 1197,
      "cid": 1198,
      "cie": 1199,
      "cih": 1200,
      "cik": 1201,
      "cim": 1202,
      "cin": 1203,
      "cip": 1204,
      "cir": 1205,
      "ciw": 1206,
      "ciy": 1207,
      "cja": 1208,
      "cje": 1209,
      "cjh": 1210,
      "cji": 1211,
      "cjk": 1212,
      "cjm": 1213,
      "cjn": 1214,
      "cjo": 1215,
      "cjp": 1216,
      "cjs": 1217,
      "cjv": 1218,
      "cjy": 1219,
      "ckb": 1220,
      "ckh": 1221,
      "ckl": 1222,
      "cko": 1223,
      "ckq": 1224,
      "ckr": 1225,
      "cks": 1226,
      "ckt": 1227,
      "cku": 1228,
      "ckv": 1229,
      "ckx": 1230,
      "cky": 1231,
      "cla": 1232,
      "clc": 1233,
      "cld": 1234,
      "cle": 1235,
      "clh": 1236,
      "cli": 1237,
      "clk": 1238,
      "cll": 1239,
      "clm": 1240,
      "clo": 1241,
      "clt": 1242,
      "clu": 1243,
      "clw": 1244,
      "cly": 1245,
      "cma": 1246,
      "cme": 1247,
      "cmi": 1248,
      "cml": 1249,
      "cmn": 1250,
      "cmo": 1251,
      "cmr": 1252,
      "cms": 1253,
      "cna": 1254,
      "cnb": 1255,
      "cnc": 1256,
      "cng": 1257,
      "cnh": 1258,
      "cni": 1259,
      "cnk": 1260,
      "cnl": 1261,
      "cnp": 1262,
      "cns": 1263,
      "cnt": 1264,
      "cnu": 1265,
      "cnw": 1266,
      "coa": 1267,
      "cob": 1268,
      "coc": 1269,
      "cod": 1270,
      "coe": 1271,
      "cof": 1272,
      "cog": 1273,
      "coh": 1274,
      "coj": 1275,
      "cok": 1276,
      "col": 1277,
      "com": 1278,
      "con": 1279,
      "coo": 1280,
      "cop": 1281,
      "coq": 1282,
      "cor": 1283,
      "cos": 1284,
      "cot": 1285,
      "cou": 1286,
      "cov": 1287,
      "cow": 1288,
      "cox": 1289,
      "coz": 1290,
      "cpa": 1291,
      "cpb": 1292,
      "cpc": 1293,
      "cpg": 1294,
      "cpn": 1295,
      "cpo": 1296,
      "cps": 1297,
      "cpu": 1298,
      "cpx": 1299,
      "cpy": 1300,
      "cra": 1301,
      "crb": 1302,
      "crc": 1303,
      "crd": 1304,
      "crf": 1305,
      "crg": 1306,
      "crh": 1307,
      "cri": 1308,
      "crj": 1309,
      "crk": 1310,
      "crl": 1311,
      "crm": 1312,
      "crn": 1313,
      "cro": 1314,
      "crq": 1315,
      "crr": 1316,
      "crs": 1317,
      "crt": 1318,
      "crv": 1319,
      "crw": 1320,
      "crx": 1321,
      "cry": 1322,
      "crz": 1323,
      "csa": 1324,
      "csb": 1325,
      "csh": 1326,
      "csi": 1327,
      "csk": 1328,
      "csm": 1329,
      "cso": 1330,
      "csp": 1331,
      "css": 1332,
      "cst": 1333,
      "csv": 1334,
      "csw": 1335,
      "csy": 1336,
      "csz": 1337,
      "cta": 1338,
      "ctd": 1339,
      "cte": 1340,
      "ctg": 1341,
      "ctl": 1342,
      "ctm": 1343,
      "ctn": 1344,
      "cto": 1345,
      "ctp": 1346,
      "cts": 1347,
      "ctt": 1348,
      "ctu": 1349,
      "ctz": 1350,
      "cua": 1351,
      "cub": 1352,
      "cuc": 1353,
      "cuh": 1354,
      "cui": 1355,
      "cuj": 1356,
      "cuk": 1357,
      "cul": 1358,
      "cuo": 1359,
      "cup": 1360,
      "cuq": 1361,
      "cur": 1362,
      "cut": 1363,
      "cuu": 1364,
      "cuv": 1365,
      "cuw": 1366,
      "cux": 1367,
      "cuy": 1368,
      "cvg": 1369,
      "cvn": 1370,
      "cwa": 1371,
      "cwb": 1372,
      "cwd": 1373,
      "cwe": 1374,
      "cwg": 1375,
      "cwt": 1376,
      "cya": 1377,
      "cyb": 1378,
      "cym": 1379,
      "cyo": 1380,
      "czh": 1381,
      "czn": 1382,
      "czo": 1383,
      "czt": 1384,
      "daa": 1385,
      "dac": 1386,
      "dad": 1387,
      "dae": 1388,
      "dag": 1389,
      "dah": 1390,
      "dai": 1391,
      "daj": 1392,
      "dak": 1393,
      "dal": 1394,
      "dam": 1395,
      "dan": 1396,
      "dao": 1397,
      "daq": 1398,
      "dar": 1399,
      "das": 1400,
      "dau": 1401,
      "dav": 1402,
      "daw": 1403,
      "dax": 1404,
      "daz": 1405,
      "dba": 1406,
      "dbb": 1407,
      "dbd": 1408,
      "dbe": 1409,
      "dbf": 1410,
      "dbg": 1411,
      "dbi": 1412,
      "dbj": 1413,
      "dbl": 1414,
      "dbm": 1415,
      "dbn": 1416,
      "dbo": 1417,
      "dbp": 1418,
      "dbq": 1419,
      "dbr": 1420,
      "dbt": 1421,
      "dbu": 1422,
      "dbw": 1423,
      "dby": 1424,
      "dcc": 1425,
      "dcr": 1426,
      "ddd": 1427,
      "dde": 1428,
      "ddg": 1429,
      "ddi": 1430,
      "ddj": 1431,
      "ddn": 1432,
      "ddo": 1433,
      "ddr": 1434,
      "dds": 1435,
      "ddw": 1436,
      "dec": 1437,
      "ded": 1438,
      "dee": 1439,
      "def": 1440,
      "deg": 1441,
      "deh": 1442,
      "dei": 1443,
      "dem": 1444,
      "deq": 1445,
      "der": 1446,
      "des": 1447,
      "deu": 1448,
      "dev": 1449,
      "dez": 1450,
      "dga": 1451,
      "dgb": 1452,
      "dgc": 1453,
      "dgd": 1454,
      "dge": 1455,
      "dgg": 1456,
      "dgh": 1457,
      "dgi": 1458,
      "dgk": 1459,
      "dgl": 1460,
      "dgn": 1461,
      "dgo": 1462,
      "dgr": 1463,
      "dgs": 1464,
      "dgw": 1465,
      "dgx": 1466,
      "dgz": 1467,
      "dhd": 1468,
      "dhg": 1469,
      "dhi": 1470,
      "dhl": 1471,
      "dhm": 1472,
      "dhn": 1473,
      "dho": 1474,
      "dhr": 1475,
      "dhs": 1476,
      "dhu": 1477,
      "dhv": 1478,
      "dhw": 1479,
      "dia": 1480,
      "dib": 1481,
      "dic": 1482,
      "did": 1483,
      "dif": 1484,
      "dig": 1485,
      "dih": 1486,
      "dii": 1487,
      "dij": 1488,
      "dik": 1489,
      "dil": 1490,
      "dim": 1491,
      "dio": 1492,
      "dip": 1493,
      "diq": 1494,
      "dir": 1495,
      "dis": 1496,
      "diu": 1497,
      "div": 1498,
      "diw": 1499,
      "dix": 1500,
      "diy": 1501,
      "diz": 1502,
      "djb": 1503,
      "djc": 1504,
      "djd": 1505,
      "dje": 1506,
      "djf": 1507,
      "dji": 1508,
      "djj": 1509,
      "djk": 1510,
      "djm": 1511,
      "djn": 1512,
      "djo": 1513,
      "djr": 1514,
      "dju": 1515,
      "djw": 1516,
      "dka": 1517,
      "dkk": 1518,
      "dkr": 1519,
      "dks": 1520,
      "dkx": 1521,
      "dlg": 1522,
      "dlk": 1523,
      "dlm": 1524,
      "dln": 1525,
      "dma": 1526,
      "dmb": 1527,
      "dmc": 1528,
      "dmd": 1529,
      "dme": 1530,
      "dmg": 1531,
      "dmk": 1532,
      "dml": 1533,
      "dmm": 1534,
      "dmo": 1535,
      "dmr": 1536,
      "dms": 1537,
      "dmu": 1538,
      "dmv": 1539,
      "dmx": 1540,
      "dmy": 1541,
      "dna": 1542,
      "dnd": 1543,
      "dne": 1544,
      "dng": 1545,
      "dni": 1546,
      "dnj": 1547,
      "dnk": 1548,
      "dnn": 1549,
      "dno": 1550,
      "dnr": 1551,
      "dnt": 1552,
      "dnu": 1553,
      "dnw": 1554,
      "dny": 1555,
      "doa": 1556,
      "dob": 1557,
      "doc": 1558,
      "doe": 1559,
      "dof": 1560,
      "doh": 1561,
      "dok": 1562,
      "dol": 1563,
      "don": 1564,
      "doo": 1565,
      "dop": 1566,
      "dor": 1567,
      "dos": 1568,
      "dot": 1569,
      "dov": 1570,
      "dow": 1571,
      "dox": 1572,
      "doy": 1573,
      "doz": 1574,
      "dpp": 1575,
      "drb": 1576,
      "drc": 1577,
      "drd": 1578,
      "dre": 1579,
      "drg": 1580,
      "dri": 1581,
      "drl": 1582,
      "drn": 1583,
      "dro": 1584,
      "drq": 1585,
      "drs": 1586,
      "drt": 1587,
      "dru": 1588,
      "dry": 1589,
      "dsb": 1590,
      "dsh": 1591,
      "dsi": 1592,
      "dsn": 1593,
      "dsq": 1594,
      "dta": 1595,
      "dtb": 1596,
      "dtd": 1597,
      "dth": 1598,
      "dti": 1599,
      "dtk": 1600,
      "dtm": 1601,
      "dtn": 1602,
      "dto": 1603,
      "dtp": 1604,
      "dtr": 1605,
      "dts": 1606,
      "dtt": 1607,
      "dtu": 1608,
      "dty": 1609,
      "dua": 1610,
      "dub": 1611,
      "duc": 1612,
      "due": 1613,
      "duf": 1614,
      "dug": 1615,
      "duh": 1616,
      "dui": 1617,
      "duk": 1618,
      "dul": 1619,
      "dum": 1620,
      "dun": 1621,
      "duo": 1622,
      "dup": 1623,
      "duq": 1624,
      "dur": 1625,
      "dus": 1626,
      "duu": 1627,
      "duv": 1628,
      "duw": 1629,
      "dux": 1630,
      "duy": 1631,
      "duz": 1632,
      "dva": 1633,
      "dwa": 1634,
      "dwr": 1635,
      "dww": 1636,
      "dwz": 1637,
      "dya": 1638,
      "dyb": 1639,
      "dyd": 1640,
      "dyi": 1641,
      "dym": 1642,
      "dyn": 1643,
      "dyo": 1644,
      "dyu": 1645,
      "dyy": 1646,
      "dza": 1647,
      "dze": 1648,
      "dzg": 1649,
      "dzl": 1650,
      "dzn": 1651,
      "dzo": 1652,
      "ebg": 1653,
      "ebo": 1654,
      "ebr": 1655,
      "ebu": 1656,
      "eee": 1657,
      "efa": 1658,
      "efe": 1659,
      "efi": 1660,
      "ega": 1661,
      "egl": 1662,
      "ego": 1663,
      "egy": 1664,
      "ehu": 1665,
      "eip": 1666,
      "eit": 1667,
      "eiv": 1668,
      "eja": 1669,
      "eka": 1670,
      "eke": 1671,
      "ekg": 1672,
      "eki": 1673,
      "ekk": 1674,
      "ekl": 1675,
      "ekm": 1676,
      "eko": 1677,
      "ekp": 1678,
      "ekr": 1679,
      "eky": 1680,
      "ele": 1681,
      "elh": 1682,
      "eli": 1683,
      "elk": 1684,
      "ell": 1685,
      "elm": 1686,
      "elo": 1687,
      "elu": 1688,
      "elx": 1689,
      "ema": 1690,
      "emb": 1691,
      "eme": 1692,
      "emg": 1693,
      "emi": 1694,
      "emk": 1695,
      "emn": 1696,
      "emp": 1697,
      "emq": 1698,
      "ems": 1699,
      "emu": 1700,
      "emw": 1701,
      "emy": 1702,
      "emz": 1703,
      "ena": 1704,
      "enb": 1705,
      "enc": 1706,
      "end": 1707,
      "enf": 1708,
      "eng": 1709,
      "enh": 1710,
      "enl": 1711,
      "enm": 1712,
      "enn": 1713,
      "eno": 1714,
      "enq": 1715,
      "enr": 1716,
      "enu": 1717,
      "env": 1718,
      "enw": 1719,
      "enx": 1720,
      "eot": 1721,
      "epi": 1722,
      "era": 1723,
      "erg": 1724,
      "erh": 1725,
      "eri": 1726,
      "erk": 1727,
      "ero": 1728,
      "err": 1729,
      "ers": 1730,
      "ert": 1731,
      "erw": 1732,
      "ese": 1733,
      "esh": 1734,
      "esi": 1735,
      "esk": 1736,
      "esq": 1737,
      "ess": 1738,
      "esu": 1739,
      "etb": 1740,
      "etn": 1741,
      "eto": 1742,
      "etr": 1743,
      "ets": 1744,
      "ett": 1745,
      "etu": 1746,
      "etx": 1747,
      "etz": 1748,
      "eus": 1749,
      "eve": 1750,
      "evh": 1751,
      "evn": 1752,
      "ewe": 1753,
      "ewo": 1754,
      "ext": 1755,
      "eya": 1756,
      "eyo": 1757,
      "eze": 1758,
      "faa": 1759,
      "fab": 1760,
      "fad": 1761,
      "faf": 1762,
      "fag": 1763,
      "fah": 1764,
      "fai": 1765,
      "faj": 1766,
      "fak": 1767,
      "fal": 1768,
      "fam": 1769,
      "fan": 1770,
      "fao": 1771,
      "fap": 1772,
      "far": 1773,
      "fau": 1774,
      "fax": 1775,
      "fay": 1776,
      "fer": 1777,
      "ffm": 1778,
      "fgr": 1779,
      "fia": 1780,
      "fie": 1781,
      "fif": 1782,
      "fij": 1783,
      "fil": 1784,
      "fin": 1785,
      "fip": 1786,
      "fir": 1787,
      "fit": 1788,
      "fiw": 1789,
      "fkk": 1790,
      "fkv": 1791,
      "fla": 1792,
      "flh": 1793,
      "fli": 1794,
      "fll": 1795,
      "fln": 1796,
      "flr": 1797,
      "fmp": 1798,
      "fmu": 1799,
      "fnb": 1800,
      "fni": 1801,
      "fod": 1802,
      "foi": 1803,
      "fon": 1804,
      "for": 1805,
      "fos": 1806,
      "fpe": 1807,
      "fqs": 1808,
      "fra": 1809,
      "frc": 1810,
      "frd": 1811,
      "frk": 1812,
      "fro": 1813,
      "frp": 1814,
      "frq": 1815,
      "frr": 1816,
      "frs": 1817,
      "frt": 1818,
      "fry": 1819,
      "fss": 1820,
      "fub": 1821,
      "fuc": 1822,
      "fud": 1823,
      "fue": 1824,
      "fuf": 1825,
      "fuh": 1826,
      "fui": 1827,
      "fuj": 1828,
      "fun": 1829,
      "fuq": 1830,
      "fur": 1831,
      "fut": 1832,
      "fuu": 1833,
      "fuv": 1834,
      "fuy": 1835,
      "fvr": 1836,
      "fwa": 1837,
      "fwe": 1838,
      "gaa": 1839,
      "gab": 1840,
      "gac": 1841,
      "gad": 1842,
      "gae": 1843,
      "gaf": 1844,
      "gag": 1845,
      "gah": 1846,
      "gai": 1847,
      "gaj": 1848,
      "gak": 1849,
      "gal": 1850,
      "gam": 1851,
      "gan": 1852,
      "gao": 1853,
      "gap": 1854,
      "gaq": 1855,
      "gar": 1856,
      "gas": 1857,
      "gat": 1858,
      "gau": 1859,
      "gaw": 1860,
      "gax": 1861,
      "gay": 1862,
      "gaz": 1863,
      "gbb": 1864,
      "gbd": 1865,
      "gbe": 1866,
      "gbf": 1867,
      "gbg": 1868,
      "gbh": 1869,
      "gbi": 1870,
      "gbj": 1871,
      "gbk": 1872,
      "gbl": 1873,
      "gbm": 1874,
      "gbn": 1875,
      "gbo": 1876,
      "gbp": 1877,
      "gbq": 1878,
      "gbr": 1879,
      "gbs": 1880,
      "gbu": 1881,
      "gbv": 1882,
      "gbw": 1883,
      "gbx": 1884,
      "gby": 1885,
      "gbz": 1886,
      "gcc": 1887,
      "gcd": 1888,
      "gce": 1889,
      "gcf": 1890,
      "gcl": 1891,
      "gcn": 1892,
      "gcr": 1893,
      "gct": 1894,
      "gda": 1895,
      "gdb": 1896,
      "gdc": 1897,
      "gdd": 1898,
      "gde": 1899,
      "gdf": 1900,
      "gdg": 1901,
      "gdh": 1902,
      "gdi": 1903,
      "gdj": 1904,
      "gdk": 1905,
      "gdl": 1906,
      "gdm": 1907,
      "gdn": 1908,
      "gdo": 1909,
      "gdq": 1910,
      "gdr": 1911,
      "gdu": 1912,
      "gdx": 1913,
      "gea": 1914,
      "geb": 1915,
      "gec": 1916,
      "ged": 1917,
      "geh": 1918,
      "gei": 1919,
      "gej": 1920,
      "gek": 1921,
      "gel": 1922,
      "geq": 1923,
      "ges": 1924,
      "gev": 1925,
      "gew": 1926,
      "gex": 1927,
      "gey": 1928,
      "gez": 1929,
      "gfk": 1930,
      "gft": 1931,
      "gga": 1932,
      "ggb": 1933,
      "ggd": 1934,
      "gge": 1935,
      "ggg": 1936,
      "ggk": 1937,
      "ggl": 1938,
      "ggt": 1939,
      "ggu": 1940,
      "ggw": 1941,
      "gha": 1942,
      "ghc": 1943,
      "ghe": 1944,
      "ghh": 1945,
      "ghk": 1946,
      "ghl": 1947,
      "ghn": 1948,
      "gho": 1949,
      "ghr": 1950,
      "ghs": 1951,
      "ght": 1952,
      "gia": 1953,
      "gid": 1954,
      "gie": 1955,
      "gig": 1956,
      "gih": 1957,
      "gii": 1958,
      "gil": 1959,
      "gim": 1960,
      "gin": 1961,
      "gip": 1962,
      "giq": 1963,
      "gir": 1964,
      "gis": 1965,
      "git": 1966,
      "giu": 1967,
      "giw": 1968,
      "gix": 1969,
      "giz": 1970,
      "gjk": 1971,
      "gjm": 1972,
      "gjn": 1973,
      "gju": 1974,
      "gka": 1975,
      "gkd": 1976,
      "gke": 1977,
      "gkn": 1978,
      "gko": 1979,
      "gkp": 1980,
      "gku": 1981,
      "gla": 1982,
      "glb": 1983,
      "glc": 1984,
      "gld": 1985,
      "gle": 1986,
      "glg": 1987,
      "glh": 1988,
      "glj": 1989,
      "glk": 1990,
      "gll": 1991,
      "glo": 1992,
      "glr": 1993,
      "glu": 1994,
      "glv": 1995,
      "glw": 1996,
      "gly": 1997,
      "gma": 1998,
      "gmb": 1999,
      "gmd": 2000,
      "gmg": 2001,
      "gmh": 2002,
      "gml": 2003,
      "gmm": 2004,
      "gmn": 2005,
      "gmu": 2006,
      "gmv": 2007,
      "gmx": 2008,
      "gmy": 2009,
      "gna": 2010,
      "gnb": 2011,
      "gnc": 2012,
      "gnd": 2013,
      "gne": 2014,
      "gng": 2015,
      "gnh": 2016,
      "gni": 2017,
      "gnj": 2018,
      "gnk": 2019,
      "gnl": 2020,
      "gnm": 2021,
      "gnn": 2022,
      "gno": 2023,
      "gnq": 2024,
      "gnr": 2025,
      "gnt": 2026,
      "gnu": 2027,
      "gnw": 2028,
      "gnz": 2029,
      "goa": 2030,
      "gob": 2031,
      "goc": 2032,
      "god": 2033,
      "goe": 2034,
      "gof": 2035,
      "gog": 2036,
      "goh": 2037,
      "goi": 2038,
      "gol": 2039,
      "gom": 2040,
      "goo": 2041,
      "gop": 2042,
      "goq": 2043,
      "gor": 2044,
      "gos": 2045,
      "got": 2046,
      "gou": 2047,
      "gow": 2048,
      "gox": 2049,
      "goy": 2050,
      "goz": 2051,
      "gpa": 2052,
      "gpe": 2053,
      "gpn": 2054,
      "gqa": 2055,
      "gqi": 2056,
      "gqn": 2057,
      "gqr": 2058,
      "gqu": 2059,
      "gra": 2060,
      "grc": 2061,
      "grd": 2062,
      "grg": 2063,
      "grh": 2064,
      "gri": 2065,
      "grj": 2066,
      "grm": 2067,
      "gro": 2068,
      "grq": 2069,
      "grr": 2070,
      "grs": 2071,
      "grt": 2072,
      "gru": 2073,
      "grv": 2074,
      "grw": 2075,
      "grx": 2076,
      "gry": 2077,
      "grz": 2078,
      "gsl": 2079,
      "gsn": 2080,
      "gso": 2081,
      "gsp": 2082,
      "gsw": 2083,
      "gta": 2084,
      "gua": 2085,
      "gub": 2086,
      "guc": 2087,
      "gud": 2088,
      "gue": 2089,
      "guf": 2090,
      "gug": 2091,
      "guh": 2092,
      "gui": 2093,
      "guj": 2094,
      "guk": 2095,
      "gul": 2096,
      "gum": 2097,
      "gun": 2098,
      "guo": 2099,
      "gup": 2100,
      "guq": 2101,
      "gur": 2102,
      "gut": 2103,
      "guu": 2104,
      "guw": 2105,
      "gux": 2106,
      "guz": 2107,
      "gva": 2108,
      "gvc": 2109,
      "gve": 2110,
      "gvf": 2111,
      "gvj": 2112,
      "gvl": 2113,
      "gvm": 2114,
      "gvn": 2115,
      "gvo": 2116,
      "gvp": 2117,
      "gvr": 2118,
      "gvs": 2119,
      "gvy": 2120,
      "gwa": 2121,
      "gwb": 2122,
      "gwc": 2123,
      "gwd": 2124,
      "gwe": 2125,
      "gwf": 2126,
      "gwg": 2127,
      "gwi": 2128,
      "gwj": 2129,
      "gwm": 2130,
      "gwn": 2131,
      "gwr": 2132,
      "gwt": 2133,
      "gwu": 2134,
      "gww": 2135,
      "gwx": 2136,
      "gxx": 2137,
      "gya": 2138,
      "gyb": 2139,
      "gyd": 2140,
      "gye": 2141,
      "gyf": 2142,
      "gyg": 2143,
      "gyi": 2144,
      "gyl": 2145,
      "gym": 2146,
      "gyn": 2147,
      "gyo": 2148,
      "gyr": 2149,
      "gyy": 2150,
      "gyz": 2151,
      "gza": 2152,
      "gzi": 2153,
      "gzn": 2154,
      "haa": 2155,
      "hac": 2156,
      "had": 2157,
      "hae": 2158,
      "hag": 2159,
      "hah": 2160,
      "haj": 2161,
      "hak": 2162,
      "hal": 2163,
      "ham": 2164,
      "han": 2165,
      "hao": 2166,
      "hap": 2167,
      "haq": 2168,
      "har": 2169,
      "has": 2170,
      "hat": 2171,
      "hau": 2172,
      "hav": 2173,
      "haw": 2174,
      "hax": 2175,
      "hay": 2176,
      "haz": 2177,
      "hba": 2178,
      "hbb": 2179,
      "hbn": 2180,
      "hbo": 2181,
      "hbs": 2182,
      "hbu": 2183,
      "hca": 2184,
      "hch": 2185,
      "hdn": 2186,
      "hdy": 2187,
      "hea": 2188,
      "heb": 2189,
      "hed": 2190,
      "heg": 2191,
      "heh": 2192,
      "hei": 2193,
      "hem": 2194,
      "her": 2195,
      "hgm": 2196,
      "hgw": 2197,
      "hhi": 2198,
      "hhr": 2199,
      "hhy": 2200,
      "hia": 2201,
      "hib": 2202,
      "hid": 2203,
      "hif": 2204,
      "hig": 2205,
      "hih": 2206,
      "hii": 2207,
      "hij": 2208,
      "hik": 2209,
      "hil": 2210,
      "hin": 2211,
      "hio": 2212,
      "hit": 2213,
      "hiw": 2214,
      "hix": 2215,
      "hji": 2216,
      "hka": 2217,
      "hke": 2218,
      "hkh": 2219,
      "hkk": 2220,
      "hla": 2221,
      "hlb": 2222,
      "hld": 2223,
      "hle": 2224,
      "hlt": 2225,
      "hlu": 2226,
      "hma": 2227,
      "hmb": 2228,
      "hmc": 2229,
      "hmd": 2230,
      "hme": 2231,
      "hmf": 2232,
      "hmg": 2233,
      "hmh": 2234,
      "hmi": 2235,
      "hmj": 2236,
      "hml": 2237,
      "hmm": 2238,
      "hmp": 2239,
      "hmq": 2240,
      "hmr": 2241,
      "hms": 2242,
      "hmt": 2243,
      "hmu": 2244,
      "hmv": 2245,
      "hmw": 2246,
      "hmy": 2247,
      "hmz": 2248,
      "hna": 2249,
      "hnd": 2250,
      "hne": 2251,
      "hng": 2252,
      "hnh": 2253,
      "hni": 2254,
      "hnj": 2255,
      "hnn": 2256,
      "hno": 2257,
      "hns": 2258,
      "hnu": 2259,
      "hoa": 2260,
      "hob": 2261,
      "hoc": 2262,
      "hod": 2263,
      "hoe": 2264,
      "hoh": 2265,
      "hoi": 2266,
      "hoj": 2267,
      "hol": 2268,
      "hom": 2269,
      "hoo": 2270,
      "hop": 2271,
      "hor": 2272,
      "hot": 2273,
      "hov": 2274,
      "how": 2275,
      "hoy": 2276,
      "hoz": 2277,
      "hpo": 2278,
      "hra": 2279,
      "hrc": 2280,
      "hre": 2281,
      "hrk": 2282,
      "hrm": 2283,
      "hro": 2284,
      "hrp": 2285,
      "hrt": 2286,
      "hru": 2287,
      "hrv": 2288,
      "hrx": 2289,
      "hrz": 2290,
      "hsb": 2291,
      "hsn": 2292,
      "hss": 2293,
      "hti": 2294,
      "hto": 2295,
      "hts": 2296,
      "htu": 2297,
      "hub": 2298,
      "huc": 2299,
      "hud": 2300,
      "hue": 2301,
      "huf": 2302,
      "hug": 2303,
      "huh": 2304,
      "hui": 2305,
      "huj": 2306,
      "huk": 2307,
      "hul": 2308,
      "hum": 2309,
      "hun": 2310,
      "huo": 2311,
      "hup": 2312,
      "huq": 2313,
      "hur": 2314,
      "hus": 2315,
      "hut": 2316,
      "huu": 2317,
      "huv": 2318,
      "huw": 2319,
      "hux": 2320,
      "huy": 2321,
      "huz": 2322,
      "hve": 2323,
      "hvk": 2324,
      "hvn": 2325,
      "hvv": 2326,
      "hwa": 2327,
      "hwc": 2328,
      "hwo": 2329,
      "hya": 2330,
      "hye": 2331,
      "hyw": 2332,
      "iai": 2333,
      "ian": 2334,
      "iar": 2335,
      "iba": 2336,
      "ibb": 2337,
      "ibd": 2338,
      "ibe": 2339,
      "ibg": 2340,
      "ibh": 2341,
      "ibl": 2342,
      "ibm": 2343,
      "ibn": 2344,
      "ibo": 2345,
      "ibr": 2346,
      "ibu": 2347,
      "iby": 2348,
      "ica": 2349,
      "ich": 2350,
      "icr": 2351,
      "ida": 2352,
      "idb": 2353,
      "idc": 2354,
      "idd": 2355,
      "ide": 2356,
      "idi": 2357,
      "idr": 2358,
      "idt": 2359,
      "idu": 2360,
      "ifa": 2361,
      "ifb": 2362,
      "ife": 2363,
      "iff": 2364,
      "ifk": 2365,
      "ifm": 2366,
      "ifu": 2367,
      "ify": 2368,
      "igb": 2369,
      "ige": 2370,
      "igg": 2371,
      "igl": 2372,
      "igm": 2373,
      "ign": 2374,
      "igo": 2375,
      "igw": 2376,
      "ihp": 2377,
      "ihw": 2378,
      "iii": 2379,
      "iin": 2380,
      "ijc": 2381,
      "ije": 2382,
      "ijj": 2383,
      "ijn": 2384,
      "ijs": 2385,
      "ike": 2386,
      "iki": 2387,
      "ikk": 2388,
      "ikl": 2389,
      "iko": 2390,
      "ikp": 2391,
      "ikr": 2392,
      "ikt": 2393,
      "ikv": 2394,
      "ikw": 2395,
      "ikx": 2396,
      "ikz": 2397,
      "ila": 2398,
      "ilb": 2399,
      "ilg": 2400,
      "ili": 2401,
      "ilk": 2402,
      "ilo": 2403,
      "ilu": 2404,
      "ilv": 2405,
      "ima": 2406,
      "imi": 2407,
      "iml": 2408,
      "imn": 2409,
      "imo": 2410,
      "imr": 2411,
      "imy": 2412,
      "inb": 2413,
      "ind": 2414,
      "ing": 2415,
      "inh": 2416,
      "inj": 2417,
      "inm": 2418,
      "inn": 2419,
      "ino": 2420,
      "inp": 2421,
      "int": 2422,
      "inz": 2423,
      "ior": 2424,
      "iou": 2425,
      "iow": 2426,
      "ipi": 2427,
      "ipo": 2428,
      "iqu": 2429,
      "ire": 2430,
      "irh": 2431,
      "iri": 2432,
      "irk": 2433,
      "irn": 2434,
      "iru": 2435,
      "irx": 2436,
      "iry": 2437,
      "isa": 2438,
      "isc": 2439,
      "isd": 2440,
      "ish": 2441,
      "isi": 2442,
      "isk": 2443,
      "isl": 2444,
      "ism": 2445,
      "isn": 2446,
      "iso": 2447,
      "ist": 2448,
      "isu": 2449,
      "ita": 2450,
      "itb": 2451,
      "itd": 2452,
      "ite": 2453,
      "iti": 2454,
      "itk": 2455,
      "itl": 2456,
      "itm": 2457,
      "ito": 2458,
      "itr": 2459,
      "its": 2460,
      "itt": 2461,
      "itv": 2462,
      "itw": 2463,
      "itx": 2464,
      "ity": 2465,
      "itz": 2466,
      "ium": 2467,
      "ivb": 2468,
      "ivv": 2469,
      "iwk": 2470,
      "iwm": 2471,
      "iwo": 2472,
      "iws": 2473,
      "ixc": 2474,
      "ixl": 2475,
      "iya": 2476,
      "iyo": 2477,
      "iyx": 2478,
      "izh": 2479,
      "izr": 2480,
      "izz": 2481,
      "jaa": 2482,
      "jab": 2483,
      "jac": 2484,
      "jad": 2485,
      "jae": 2486,
      "jaf": 2487,
      "jah": 2488,
      "jaj": 2489,
      "jak": 2490,
      "jal": 2491,
      "jam": 2492,
      "jan": 2493,
      "jao": 2494,
      "jaq": 2495,
      "jas": 2496,
      "jat": 2497,
      "jau": 2498,
      "jav": 2499,
      "jax": 2500,
      "jay": 2501,
      "jaz": 2502,
      "jbi": 2503,
      "jbj": 2504,
      "jbk": 2505,
      "jbn": 2506,
      "jbr": 2507,
      "jbt": 2508,
      "jbu": 2509,
      "jbw": 2510,
      "jct": 2511,
      "jda": 2512,
      "jdg": 2513,
      "jdt": 2514,
      "jeb": 2515,
      "jee": 2516,
      "jeh": 2517,
      "jei": 2518,
      "jek": 2519,
      "jel": 2520,
      "jen": 2521,
      "jer": 2522,
      "jet": 2523,
      "jeu": 2524,
      "jgb": 2525,
      "jge": 2526,
      "jgo": 2527,
      "jhi": 2528,
      "jia": 2529,
      "jib": 2530,
      "jic": 2531,
      "jid": 2532,
      "jie": 2533,
      "jig": 2534,
      "jih": 2535,
      "jii": 2536,
      "jil": 2537,
      "jim": 2538,
      "jio": 2539,
      "jiq": 2540,
      "jit": 2541,
      "jiu": 2542,
      "jiv": 2543,
      "jiy": 2544,
      "jje": 2545,
      "jka": 2546,
      "jkm": 2547,
      "jko": 2548,
      "jkr": 2549,
      "jku": 2550,
      "jle": 2551,
      "jma": 2552,
      "jmb": 2553,
      "jmc": 2554,
      "jmd": 2555,
      "jmi": 2556,
      "jml": 2557,
      "jmn": 2558,
      "jmr": 2559,
      "jms": 2560,
      "jmw": 2561,
      "jmx": 2562,
      "jna": 2563,
      "jnd": 2564,
      "jng": 2565,
      "jni": 2566,
      "jnj": 2567,
      "jnl": 2568,
      "jns": 2569,
      "job": 2570,
      "jod": 2571,
      "jor": 2572,
      "jow": 2573,
      "jpn": 2574,
      "jpr": 2575,
      "jqr": 2576,
      "jra": 2577,
      "jrr": 2578,
      "jru": 2579,
      "jua": 2580,
      "jub": 2581,
      "juc": 2582,
      "jud": 2583,
      "juh": 2584,
      "jui": 2585,
      "juk": 2586,
      "jul": 2587,
      "jum": 2588,
      "jun": 2589,
      "juo": 2590,
      "jup": 2591,
      "jur": 2592,
      "jut": 2593,
      "juu": 2594,
      "juw": 2595,
      "juy": 2596,
      "jvd": 2597,
      "jvn": 2598,
      "jwi": 2599,
      "jya": 2600,
      "jye": 2601,
      "jyy": 2602,
      "kaa": 2603,
      "kab": 2604,
      "kac": 2605,
      "kad": 2606,
      "kae": 2607,
      "kaf": 2608,
      "kag": 2609,
      "kah": 2610,
      "kai": 2611,
      "kaj": 2612,
      "kak": 2613,
      "kal": 2614,
      "kam": 2615,
      "kan": 2616,
      "kao": 2617,
      "kap": 2618,
      "kaq": 2619,
      "kas": 2620,
      "kat": 2621,
      "kaw": 2622,
      "kax": 2623,
      "kay": 2624,
      "kaz": 2625,
      "kba": 2626,
      "kbb": 2627,
      "kbc": 2628,
      "kbd": 2629,
      "kbe": 2630,
      "kbg": 2631,
      "kbh": 2632,
      "kbi": 2633,
      "kbj": 2634,
      "kbk": 2635,
      "kbl": 2636,
      "kbm": 2637,
      "kbn": 2638,
      "kbo": 2639,
      "kbp": 2640,
      "kbq": 2641,
      "kbr": 2642,
      "kbs": 2643,
      "kbt": 2644,
      "kbu": 2645,
      "kbv": 2646,
      "kbw": 2647,
      "kbx": 2648,
      "kby": 2649,
      "kbz": 2650,
      "kca": 2651,
      "kcb": 2652,
      "kcc": 2653,
      "kcd": 2654,
      "kcf": 2655,
      "kcg": 2656,
      "kci": 2657,
      "kcj": 2658,
      "kck": 2659,
      "kcl": 2660,
      "kcm": 2661,
      "kcn": 2662,
      "kco": 2663,
      "kcp": 2664,
      "kcq": 2665,
      "kcr": 2666,
      "kcs": 2667,
      "kct": 2668,
      "kcu": 2669,
      "kcv": 2670,
      "kcw": 2671,
      "kcx": 2672,
      "kcy": 2673,
      "kcz": 2674,
      "kda": 2675,
      "kdc": 2676,
      "kdd": 2677,
      "kde": 2678,
      "kdf": 2679,
      "kdg": 2680,
      "kdh": 2681,
      "kdi": 2682,
      "kdj": 2683,
      "kdk": 2684,
      "kdl": 2685,
      "kdm": 2686,
      "kdn": 2687,
      "kdp": 2688,
      "kdq": 2689,
      "kdr": 2690,
      "kdt": 2691,
      "kdu": 2692,
      "kdw": 2693,
      "kdx": 2694,
      "kdy": 2695,
      "kdz": 2696,
      "kea": 2697,
      "keb": 2698,
      "kec": 2699,
      "ked": 2700,
      "kee": 2701,
      "kef": 2702,
      "keg": 2703,
      "keh": 2704,
      "kei": 2705,
      "kej": 2706,
      "kek": 2707,
      "kel": 2708,
      "kem": 2709,
      "ken": 2710,
      "keo": 2711,
      "kep": 2712,
      "keq": 2713,
      "ker": 2714,
      "kes": 2715,
      "ket": 2716,
      "keu": 2717,
      "kev": 2718,
      "kew": 2719,
      "key": 2720,
      "kez": 2721,
      "kfa": 2722,
      "kfb": 2723,
      "kfc": 2724,
      "kfd": 2725,
      "kfe": 2726,
      "kff": 2727,
      "kfg": 2728,
      "kfh": 2729,
      "kfk": 2730,
      "kfl": 2731,
      "kfm": 2732,
      "kfn": 2733,
      "kfo": 2734,
      "kfp": 2735,
      "kfq": 2736,
      "kfr": 2737,
      "kfs": 2738,
      "kft": 2739,
      "kfu": 2740,
      "kfv": 2741,
      "kfw": 2742,
      "kfx": 2743,
      "kfy": 2744,
      "kfz": 2745,
      "kga": 2746,
      "kgb": 2747,
      "kge": 2748,
      "kgf": 2749,
      "kgg": 2750,
      "kgj": 2751,
      "kgk": 2752,
      "kgl": 2753,
      "kgn": 2754,
      "kgo": 2755,
      "kgp": 2756,
      "kgq": 2757,
      "kgr": 2758,
      "kgs": 2759,
      "kgt": 2760,
      "kgu": 2761,
      "kgv": 2762,
      "kgw": 2763,
      "kgx": 2764,
      "kgy": 2765,
      "kha": 2766,
      "khb": 2767,
      "khc": 2768,
      "khd": 2769,
      "khe": 2770,
      "khf": 2771,
      "khg": 2772,
      "khh": 2773,
      "khj": 2774,
      "khk": 2775,
      "khl": 2776,
      "khm": 2777,
      "khn": 2778,
      "kho": 2779,
      "khp": 2780,
      "khq": 2781,
      "khr": 2782,
      "khs": 2783,
      "kht": 2784,
      "khu": 2785,
      "khv": 2786,
      "khw": 2787,
      "khx": 2788,
      "khy": 2789,
      "khz": 2790,
      "kia": 2791,
      "kib": 2792,
      "kic": 2793,
      "kid": 2794,
      "kie": 2795,
      "kif": 2796,
      "kig": 2797,
      "kih": 2798,
      "kii": 2799,
      "kij": 2800,
      "kik": 2801,
      "kil": 2802,
      "kim": 2803,
      "kin": 2804,
      "kio": 2805,
      "kip": 2806,
      "kiq": 2807,
      "kir": 2808,
      "kis": 2809,
      "kit": 2810,
      "kiu": 2811,
      "kiv": 2812,
      "kiw": 2813,
      "kix": 2814,
      "kiy": 2815,
      "kiz": 2816,
      "kja": 2817,
      "kjb": 2818,
      "kjc": 2819,
      "kjd": 2820,
      "kje": 2821,
      "kjg": 2822,
      "kjh": 2823,
      "kji": 2824,
      "kjj": 2825,
      "kjk": 2826,
      "kjl": 2827,
      "kjm": 2828,
      "kjn": 2829,
      "kjo": 2830,
      "kjp": 2831,
      "kjq": 2832,
      "kjr": 2833,
      "kjs": 2834,
      "kjt": 2835,
      "kju": 2836,
      "kjv": 2837,
      "kjx": 2838,
      "kjy": 2839,
      "kjz": 2840,
      "kka": 2841,
      "kkb": 2842,
      "kkc": 2843,
      "kkd": 2844,
      "kke": 2845,
      "kkf": 2846,
      "kkg": 2847,
      "kkh": 2848,
      "kki": 2849,
      "kkj": 2850,
      "kkk": 2851,
      "kkl": 2852,
      "kkm": 2853,
      "kko": 2854,
      "kkp": 2855,
      "kkq": 2856,
      "kkr": 2857,
      "kks": 2858,
      "kkt": 2859,
      "kkv": 2860,
      "kkw": 2861,
      "kkx": 2862,
      "kky": 2863,
      "kkz": 2864,
      "kla": 2865,
      "klb": 2866,
      "klc": 2867,
      "kld": 2868,
      "kle": 2869,
      "klf": 2870,
      "klg": 2871,
      "klh": 2872,
      "kli": 2873,
      "klj": 2874,
      "klk": 2875,
      "kll": 2876,
      "klm": 2877,
      "kln": 2878,
      "klo": 2879,
      "klp": 2880,
      "klq": 2881,
      "klr": 2882,
      "kls": 2883,
      "klt": 2884,
      "klu": 2885,
      "klv": 2886,
      "klw": 2887,
      "klx": 2888,
      "kly": 2889,
      "klz": 2890,
      "kma": 2891,
      "kmb": 2892,
      "kmc": 2893,
      "kmd": 2894,
      "kme": 2895,
      "kmf": 2896,
      "kmg": 2897,
      "kmh": 2898,
      "kmi": 2899,
      "kmj": 2900,
      "kmk": 2901,
      "kml": 2902,
      "kmm": 2903,
      "kmn": 2904,
      "kmo": 2905,
      "kmp": 2906,
      "kmq": 2907,
      "kmr": 2908,
      "kms": 2909,
      "kmt": 2910,
      "kmu": 2911,
      "kmv": 2912,
      "kmw": 2913,
      "kmx": 2914,
      "kmy": 2915,
      "kmz": 2916,
      "kna": 2917,
      "knb": 2918,
      "knc": 2919,
      "knd": 2920,
      "kne": 2921,
      "knf": 2922,
      "kng": 2923,
      "kni": 2924,
      "knj": 2925,
      "knk": 2926,
      "knl": 2927,
      "knm": 2928,
      "knn": 2929,
      "kno": 2930,
      "knp": 2931,
      "knq": 2932,
      "knr": 2933,
      "kns": 2934,
      "knt": 2935,
      "knu": 2936,
      "knv": 2937,
      "knw": 2938,
      "knx": 2939,
      "kny": 2940,
      "knz": 2941,
      "koa": 2942,
      "koc": 2943,
      "kod": 2944,
      "koe": 2945,
      "kof": 2946,
      "kog": 2947,
      "koh": 2948,
      "koi": 2949,
      "kol": 2950,
      "koo": 2951,
      "kop": 2952,
      "koq": 2953,
      "kor": 2954,
      "kos": 2955,
      "kot": 2956,
      "kou": 2957,
      "kov": 2958,
      "kow": 2959,
      "koy": 2960,
      "koz": 2961,
      "kpa": 2962,
      "kpb": 2963,
      "kpc": 2964,
      "kpd": 2965,
      "kpf": 2966,
      "kpg": 2967,
      "kph": 2968,
      "kpi": 2969,
      "kpj": 2970,
      "kpk": 2971,
      "kpl": 2972,
      "kpm": 2973,
      "kpn": 2974,
      "kpo": 2975,
      "kpq": 2976,
      "kpr": 2977,
      "kps": 2978,
      "kpt": 2979,
      "kpu": 2980,
      "kpv": 2981,
      "kpw": 2982,
      "kpx": 2983,
      "kpy": 2984,
      "kpz": 2985,
      "kqa": 2986,
      "kqb": 2987,
      "kqc": 2988,
      "kqd": 2989,
      "kqe": 2990,
      "kqf": 2991,
      "kqg": 2992,
      "kqi": 2993,
      "kqj": 2994,
      "kqk": 2995,
      "kql": 2996,
      "kqm": 2997,
      "kqn": 2998,
      "kqo": 2999,
      "kqp": 3000,
      "kqq": 3001,
      "kqr": 3002,
      "kqs": 3003,
      "kqt": 3004,
      "kqu": 3005,
      "kqv": 3006,
      "kqw": 3007,
      "kqx": 3008,
      "kqy": 3009,
      "kqz": 3010,
      "kra": 3011,
      "krb": 3012,
      "krc": 3013,
      "krd": 3014,
      "kre": 3015,
      "krf": 3016,
      "krh": 3017,
      "kri": 3018,
      "krj": 3019,
      "krk": 3020,
      "krl": 3021,
      "krn": 3022,
      "krp": 3023,
      "krr": 3024,
      "krs": 3025,
      "krt": 3026,
      "kru": 3027,
      "krv": 3028,
      "krw": 3029,
      "krx": 3030,
      "kry": 3031,
      "krz": 3032,
      "ksb": 3033,
      "ksc": 3034,
      "ksd": 3035,
      "kse": 3036,
      "ksf": 3037,
      "ksg": 3038,
      "ksh": 3039,
      "ksi": 3040,
      "ksj": 3041,
      "ksk": 3042,
      "ksl": 3043,
      "ksm": 3044,
      "ksn": 3045,
      "ksp": 3046,
      "ksq": 3047,
      "ksr": 3048,
      "kss": 3049,
      "kst": 3050,
      "ksu": 3051,
      "ksv": 3052,
      "ksw": 3053,
      "ksx": 3054,
      "ksy": 3055,
      "ksz": 3056,
      "kta": 3057,
      "ktb": 3058,
      "ktc": 3059,
      "ktd": 3060,
      "kte": 3061,
      "ktf": 3062,
      "ktg": 3063,
      "kth": 3064,
      "kti": 3065,
      "ktj": 3066,
      "ktk": 3067,
      "ktl": 3068,
      "ktm": 3069,
      "ktn": 3070,
      "kto": 3071,
      "ktp": 3072,
      "kts": 3073,
      "ktt": 3074,
      "ktu": 3075,
      "ktv": 3076,
      "ktw": 3077,
      "ktx": 3078,
      "kty": 3079,
      "ktz": 3080,
      "kua": 3081,
      "kub": 3082,
      "kuc": 3083,
      "kud": 3084,
      "kue": 3085,
      "kuf": 3086,
      "kug": 3087,
      "kuh": 3088,
      "kui": 3089,
      "kuj": 3090,
      "kuk": 3091,
      "kul": 3092,
      "kum": 3093,
      "kun": 3094,
      "kuo": 3095,
      "kup": 3096,
      "kuq": 3097,
      "kus": 3098,
      "kut": 3099,
      "kuu": 3100,
      "kuv": 3101,
      "kuw": 3102,
      "kux": 3103,
      "kuy": 3104,
      "kuz": 3105,
      "kva": 3106,
      "kvb": 3107,
      "kvc": 3108,
      "kvd": 3109,
      "kve": 3110,
      "kvf": 3111,
      "kvg": 3112,
      "kvh": 3113,
      "kvi": 3114,
      "kvj": 3115,
      "kvl": 3116,
      "kvm": 3117,
      "kvn": 3118,
      "kvo": 3119,
      "kvp": 3120,
      "kvq": 3121,
      "kvr": 3122,
      "kvu": 3123,
      "kvv": 3124,
      "kvw": 3125,
      "kvx": 3126,
      "kvy": 3127,
      "kvz": 3128,
      "kwa": 3129,
      "kwb": 3130,
      "kwc": 3131,
      "kwd": 3132,
      "kwe": 3133,
      "kwf": 3134,
      "kwg": 3135,
      "kwh": 3136,
      "kwi": 3137,
      "kwj": 3138,
      "kwk": 3139,
      "kwl": 3140,
      "kwm": 3141,
      "kwn": 3142,
      "kwo": 3143,
      "kwp": 3144,
      "kwr": 3145,
      "kws": 3146,
      "kwt": 3147,
      "kwu": 3148,
      "kwv": 3149,
      "kww": 3150,
      "kwx": 3151,
      "kwy": 3152,
      "kwz": 3153,
      "kxa": 3154,
      "kxb": 3155,
      "kxc": 3156,
      "kxd": 3157,
      "kxf": 3158,
      "kxh": 3159,
      "kxi": 3160,
      "kxj": 3161,
      "kxk": 3162,
      "kxm": 3163,
      "kxn": 3164,
      "kxo": 3165,
      "kxp": 3166,
      "kxq": 3167,
      "kxr": 3168,
      "kxs": 3169,
      "kxt": 3170,
      "kxv": 3171,
      "kxw": 3172,
      "kxx": 3173,
      "kxy": 3174,
      "kxz": 3175,
      "kya": 3176,
      "kyb": 3177,
      "kyc": 3178,
      "kyd": 3179,
      "kye": 3180,
      "kyf": 3181,
      "kyg": 3182,
      "kyh": 3183,
      "kyi": 3184,
      "kyj": 3185,
      "kyk": 3186,
      "kyl": 3187,
      "kyn": 3188,
      "kyo": 3189,
      "kyq": 3190,
      "kyr": 3191,
      "kys": 3192,
      "kyt": 3193,
      "kyu": 3194,
      "kyw": 3195,
      "kyx": 3196,
      "kyy": 3197,
      "kyz": 3198,
      "kza": 3199,
      "kzb": 3200,
      "kzc": 3201,
      "kzd": 3202,
      "kzf": 3203,
      "kzg": 3204,
      "kzi": 3205,
      "kzk": 3206,
      "kzl": 3207,
      "kzm": 3208,
      "kzn": 3209,
      "kzo": 3210,
      "kzp": 3211,
      "kzq": 3212,
      "kzr": 3213,
      "kzs": 3214,
      "kzu": 3215,
      "kzv": 3216,
      "kzx": 3217,
      "kzy": 3218,
      "kzz": 3219,
      "laa": 3220,
      "lac": 3221,
      "lad": 3222,
      "lae": 3223,
      "laf": 3224,
      "lag": 3225,
      "lai": 3226,
      "laj": 3227,
      "lak": 3228,
      "lal": 3229,
      "lam": 3230,
      "lan": 3231,
      "lao": 3232,
      "lap": 3233,
      "laq": 3234,
      "lar": 3235,
      "las": 3236,
      "lat": 3237,
      "lav": 3238,
      "law": 3239,
      "lax": 3240,
      "laz": 3241,
      "lbb": 3242,
      "lbc": 3243,
      "lbe": 3244,
      "lbf": 3245,
      "lbj": 3246,
      "lbk": 3247,
      "lbl": 3248,
      "lbm": 3249,
      "lbn": 3250,
      "lbo": 3251,
      "lbq": 3252,
      "lbr": 3253,
      "lbt": 3254,
      "lbu": 3255,
      "lbv": 3256,
      "lbw": 3257,
      "lbx": 3258,
      "lby": 3259,
      "lbz": 3260,
      "lcc": 3261,
      "lcd": 3262,
      "lce": 3263,
      "lcf": 3264,
      "lch": 3265,
      "lcl": 3266,
      "lcm": 3267,
      "lcp": 3268,
      "lcq": 3269,
      "lcs": 3270,
      "ldb": 3271,
      "ldd": 3272,
      "ldg": 3273,
      "ldh": 3274,
      "ldi": 3275,
      "ldj": 3276,
      "ldk": 3277,
      "ldl": 3278,
      "ldm": 3279,
      "ldo": 3280,
      "ldp": 3281,
      "ldq": 3282,
      "lea": 3283,
      "leb": 3284,
      "lec": 3285,
      "led": 3286,
      "lee": 3287,
      "lef": 3288,
      "leh": 3289,
      "lei": 3290,
      "lej": 3291,
      "lek": 3292,
      "lel": 3293,
      "lem": 3294,
      "leo": 3295,
      "lep": 3296,
      "leq": 3297,
      "ler": 3298,
      "les": 3299,
      "let": 3300,
      "leu": 3301,
      "lev": 3302,
      "lew": 3303,
      "lex": 3304,
      "ley": 3305,
      "lez": 3306,
      "lfa": 3307,
      "lga": 3308,
      "lgb": 3309,
      "lgg": 3310,
      "lgh": 3311,
      "lgi": 3312,
      "lgk": 3313,
      "lgl": 3314,
      "lgm": 3315,
      "lgn": 3316,
      "lgq": 3317,
      "lgr": 3318,
      "lgt": 3319,
      "lgu": 3320,
      "lgz": 3321,
      "lha": 3322,
      "lhh": 3323,
      "lhi": 3324,
      "lhl": 3325,
      "lhm": 3326,
      "lhn": 3327,
      "lhp": 3328,
      "lhs": 3329,
      "lht": 3330,
      "lhu": 3331,
      "lia": 3332,
      "lib": 3333,
      "lic": 3334,
      "lid": 3335,
      "lie": 3336,
      "lif": 3337,
      "lig": 3338,
      "lih": 3339,
      "lij": 3340,
      "lik": 3341,
      "lil": 3342,
      "lim": 3343,
      "lin": 3344,
      "lio": 3345,
      "lip": 3346,
      "liq": 3347,
      "lis": 3348,
      "lit": 3349,
      "liu": 3350,
      "liv": 3351,
      "liw": 3352,
      "lix": 3353,
      "liy": 3354,
      "liz": 3355,
      "lja": 3356,
      "lje": 3357,
      "lji": 3358,
      "ljl": 3359,
      "ljp": 3360,
      "ljw": 3361,
      "ljx": 3362,
      "lka": 3363,
      "lkb": 3364,
      "lkc": 3365,
      "lkd": 3366,
      "lke": 3367,
      "lkh": 3368,
      "lki": 3369,
      "lkj": 3370,
      "lkl": 3371,
      "lkm": 3372,
      "lkn": 3373,
      "lko": 3374,
      "lkr": 3375,
      "lks": 3376,
      "lkt": 3377,
      "lku": 3378,
      "lky": 3379,
      "lla": 3380,
      "llb": 3381,
      "llc": 3382,
      "lld": 3383,
      "lle": 3384,
      "llf": 3385,
      "llg": 3386,
      "llh": 3387,
      "lli": 3388,
      "llk": 3389,
      "lll": 3390,
      "llm": 3391,
      "lln": 3392,
      "llp": 3393,
      "llq": 3394,
      "llu": 3395,
      "llx": 3396,
      "lma": 3397,
      "lmb": 3398,
      "lmc": 3399,
      "lmd": 3400,
      "lme": 3401,
      "lmf": 3402,
      "lmg": 3403,
      "lmi": 3404,
      "lmj": 3405,
      "lmk": 3406,
      "lml": 3407,
      "lmn": 3408,
      "lmo": 3409,
      "lmp": 3410,
      "lmq": 3411,
      "lmr": 3412,
      "lmu": 3413,
      "lmv": 3414,
      "lmw": 3415,
      "lmx": 3416,
      "lmy": 3417,
      "lna": 3418,
      "lnb": 3419,
      "lnd": 3420,
      "lnh": 3421,
      "lni": 3422,
      "lnj": 3423,
      "lnl": 3424,
      "lnm": 3425,
      "lnn": 3426,
      "lno": 3427,
      "lns": 3428,
      "lnu": 3429,
      "lnz": 3430,
      "loa": 3431,
      "lob": 3432,
      "loc": 3433,
      "loe": 3434,
      "lof": 3435,
      "log": 3436,
      "loh": 3437,
      "loi": 3438,
      "loj": 3439,
      "lok": 3440,
      "lol": 3441,
      "lom": 3442,
      "lon": 3443,
      "loo": 3444,
      "lop": 3445,
      "loq": 3446,
      "lor": 3447,
      "los": 3448,
      "lot": 3449,
      "lou": 3450,
      "low": 3451,
      "lox": 3452,
      "loy": 3453,
      "loz": 3454,
      "lpa": 3455,
      "lpe": 3456,
      "lpn": 3457,
      "lpo": 3458,
      "lpx": 3459,
      "lra": 3460,
      "lrc": 3461,
      "lre": 3462,
      "lrg": 3463,
      "lri": 3464,
      "lrl": 3465,
      "lrm": 3466,
      "lrn": 3467,
      "lro": 3468,
      "lrr": 3469,
      "lrt": 3470,
      "lrv": 3471,
      "lrz": 3472,
      "lsa": 3473,
      "lsd": 3474,
      "lse": 3475,
      "lsh": 3476,
      "lsi": 3477,
      "lsm": 3478,
      "lsr": 3479,
      "lss": 3480,
      "ltc": 3481,
      "lth": 3482,
      "lti": 3483,
      "ltn": 3484,
      "lto": 3485,
      "lts": 3486,
      "ltu": 3487,
      "ltz": 3488,
      "lua": 3489,
      "lub": 3490,
      "luc": 3491,
      "lud": 3492,
      "lue": 3493,
      "luf": 3494,
      "lug": 3495,
      "lui": 3496,
      "luj": 3497,
      "luk": 3498,
      "lul": 3499,
      "lum": 3500,
      "lun": 3501,
      "luo": 3502,
      "lup": 3503,
      "luq": 3504,
      "lur": 3505,
      "lus": 3506,
      "lut": 3507,
      "luv": 3508,
      "luw": 3509,
      "luz": 3510,
      "lva": 3511,
      "lvi": 3512,
      "lvk": 3513,
      "lvs": 3514,
      "lvu": 3515,
      "lwa": 3516,
      "lwe": 3517,
      "lwg": 3518,
      "lwh": 3519,
      "lwl": 3520,
      "lwm": 3521,
      "lwo": 3522,
      "lwt": 3523,
      "lwu": 3524,
      "lww": 3525,
      "lxm": 3526,
      "lya": 3527,
      "lyg": 3528,
      "lyn": 3529,
      "lzh": 3530,
      "lzl": 3531,
      "lzn": 3532,
      "lzz": 3533,
      "maa": 3534,
      "mab": 3535,
      "mad": 3536,
      "mae": 3537,
      "maf": 3538,
      "mag": 3539,
      "mah": 3540,
      "mai": 3541,
      "maj": 3542,
      "mak": 3543,
      "mal": 3544,
      "mam": 3545,
      "maq": 3546,
      "mar": 3547,
      "mas": 3548,
      "mat": 3549,
      "mau": 3550,
      "mav": 3551,
      "maw": 3552,
      "max": 3553,
      "maz": 3554,
      "mba": 3555,
      "mbb": 3556,
      "mbc": 3557,
      "mbd": 3558,
      "mbe": 3559,
      "mbf": 3560,
      "mbh": 3561,
      "mbi": 3562,
      "mbj": 3563,
      "mbk": 3564,
      "mbl": 3565,
      "mbm": 3566,
      "mbn": 3567,
      "mbo": 3568,
      "mbp": 3569,
      "mbq": 3570,
      "mbr": 3571,
      "mbs": 3572,
      "mbt": 3573,
      "mbu": 3574,
      "mbv": 3575,
      "mbw": 3576,
      "mbx": 3577,
      "mby": 3578,
      "mbz": 3579,
      "mca": 3580,
      "mcb": 3581,
      "mcc": 3582,
      "mcd": 3583,
      "mce": 3584,
      "mcf": 3585,
      "mcg": 3586,
      "mch": 3587,
      "mci": 3588,
      "mcj": 3589,
      "mck": 3590,
      "mcl": 3591,
      "mcm": 3592,
      "mcn": 3593,
      "mco": 3594,
      "mcp": 3595,
      "mcq": 3596,
      "mcr": 3597,
      "mcs": 3598,
      "mct": 3599,
      "mcu": 3600,
      "mcv": 3601,
      "mcw": 3602,
      "mcx": 3603,
      "mcy": 3604,
      "mcz": 3605,
      "mda": 3606,
      "mdb": 3607,
      "mdc": 3608,
      "mdd": 3609,
      "mde": 3610,
      "mdf": 3611,
      "mdg": 3612,
      "mdh": 3613,
      "mdi": 3614,
      "mdj": 3615,
      "mdk": 3616,
      "mdm": 3617,
      "mdn": 3618,
      "mdp": 3619,
      "mdq": 3620,
      "mdr": 3621,
      "mds": 3622,
      "mdt": 3623,
      "mdu": 3624,
      "mdv": 3625,
      "mdw": 3626,
      "mdx": 3627,
      "mdy": 3628,
      "mdz": 3629,
      "mea": 3630,
      "meb": 3631,
      "mec": 3632,
      "med": 3633,
      "mee": 3634,
      "mef": 3635,
      "meh": 3636,
      "mei": 3637,
      "mej": 3638,
      "mek": 3639,
      "mel": 3640,
      "mem": 3641,
      "men": 3642,
      "meo": 3643,
      "mep": 3644,
      "meq": 3645,
      "mer": 3646,
      "mes": 3647,
      "met": 3648,
      "meu": 3649,
      "mev": 3650,
      "mew": 3651,
      "mey": 3652,
      "mez": 3653,
      "mfa": 3654,
      "mfb": 3655,
      "mfc": 3656,
      "mfd": 3657,
      "mfe": 3658,
      "mff": 3659,
      "mfg": 3660,
      "mfh": 3661,
      "mfi": 3662,
      "mfj": 3663,
      "mfk": 3664,
      "mfl": 3665,
      "mfm": 3666,
      "mfn": 3667,
      "mfo": 3668,
      "mfp": 3669,
      "mfq": 3670,
      "mfr": 3671,
      "mft": 3672,
      "mfu": 3673,
      "mfv": 3674,
      "mfw": 3675,
      "mfx": 3676,
      "mfy": 3677,
      "mfz": 3678,
      "mgb": 3679,
      "mgc": 3680,
      "mgd": 3681,
      "mge": 3682,
      "mgf": 3683,
      "mgg": 3684,
      "mgh": 3685,
      "mgi": 3686,
      "mgj": 3687,
      "mgk": 3688,
      "mgl": 3689,
      "mgm": 3690,
      "mgn": 3691,
      "mgo": 3692,
      "mgp": 3693,
      "mgq": 3694,
      "mgr": 3695,
      "mgs": 3696,
      "mgt": 3697,
      "mgu": 3698,
      "mgv": 3699,
      "mgw": 3700,
      "mgy": 3701,
      "mgz": 3702,
      "mha": 3703,
      "mhb": 3704,
      "mhc": 3705,
      "mhd": 3706,
      "mhe": 3707,
      "mhf": 3708,
      "mhg": 3709,
      "mhi": 3710,
      "mhj": 3711,
      "mhk": 3712,
      "mhl": 3713,
      "mhm": 3714,
      "mhn": 3715,
      "mho": 3716,
      "mhp": 3717,
      "mhq": 3718,
      "mhr": 3719,
      "mhs": 3720,
      "mht": 3721,
      "mhu": 3722,
      "mhw": 3723,
      "mhx": 3724,
      "mhy": 3725,
      "mhz": 3726,
      "mia": 3727,
      "mib": 3728,
      "mic": 3729,
      "mid": 3730,
      "mie": 3731,
      "mif": 3732,
      "mig": 3733,
      "mih": 3734,
      "mii": 3735,
      "mij": 3736,
      "mik": 3737,
      "mil": 3738,
      "mim": 3739,
      "min": 3740,
      "mio": 3741,
      "mip": 3742,
      "miq": 3743,
      "mir": 3744,
      "mit": 3745,
      "miu": 3746,
      "miw": 3747,
      "mix": 3748,
      "miy": 3749,
      "miz": 3750,
      "mjc": 3751,
      "mjd": 3752,
      "mje": 3753,
      "mjg": 3754,
      "mjh": 3755,
      "mji": 3756,
      "mjj": 3757,
      "mjk": 3758,
      "mjl": 3759,
      "mjm": 3760,
      "mjn": 3761,
      "mjo": 3762,
      "mjp": 3763,
      "mjq": 3764,
      "mjr": 3765,
      "mjs": 3766,
      "mjt": 3767,
      "mju": 3768,
      "mjv": 3769,
      "mjw": 3770,
      "mjx": 3771,
      "mjy": 3772,
      "mjz": 3773,
      "mka": 3774,
      "mkb": 3775,
      "mkc": 3776,
      "mkd": 3777,
      "mke": 3778,
      "mkf": 3779,
      "mkg": 3780,
      "mki": 3781,
      "mkj": 3782,
      "mkk": 3783,
      "mkl": 3784,
      "mkm": 3785,
      "mkn": 3786,
      "mko": 3787,
      "mkp": 3788,
      "mkq": 3789,
      "mkr": 3790,
      "mks": 3791,
      "mkt": 3792,
      "mku": 3793,
      "mkv": 3794,
      "mkw": 3795,
      "mkx": 3796,
      "mky": 3797,
      "mkz": 3798,
      "mla": 3799,
      "mlb": 3800,
      "mlc": 3801,
      "mle": 3802,
      "mlf": 3803,
      "mlh": 3804,
      "mli": 3805,
      "mlj": 3806,
      "mlk": 3807,
      "mll": 3808,
      "mlm": 3809,
      "mln": 3810,
      "mlo": 3811,
      "mlp": 3812,
      "mlq": 3813,
      "mlr": 3814,
      "mls": 3815,
      "mlt": 3816,
      "mlu": 3817,
      "mlv": 3818,
      "mlw": 3819,
      "mlx": 3820,
      "mlz": 3821,
      "mma": 3822,
      "mmb": 3823,
      "mmc": 3824,
      "mmd": 3825,
      "mme": 3826,
      "mmf": 3827,
      "mmg": 3828,
      "mmh": 3829,
      "mmi": 3830,
      "mmj": 3831,
      "mmk": 3832,
      "mml": 3833,
      "mmm": 3834,
      "mmn": 3835,
      "mmo": 3836,
      "mmp": 3837,
      "mmq": 3838,
      "mmr": 3839,
      "mmt": 3840,
      "mmu": 3841,
      "mmv": 3842,
      "mmw": 3843,
      "mmx": 3844,
      "mmy": 3845,
      "mmz": 3846,
      "mna": 3847,
      "mnb": 3848,
      "mnc": 3849,
      "mnd": 3850,
      "mne": 3851,
      "mnf": 3852,
      "mng": 3853,
      "mnh": 3854,
      "mni": 3855,
      "mnj": 3856,
      "mnk": 3857,
      "mnl": 3858,
      "mnm": 3859,
      "mnn": 3860,
      "mnp": 3861,
      "mnq": 3862,
      "mnr": 3863,
      "mns": 3864,
      "mnu": 3865,
      "mnv": 3866,
      "mnw": 3867,
      "mnx": 3868,
      "mny": 3869,
      "mnz": 3870,
      "moa": 3871,
      "moc": 3872,
      "moe": 3873,
      "mog": 3874,
      "moh": 3875,
      "moi": 3876,
      "moj": 3877,
      "mok": 3878,
      "mom": 3879,
      "moo": 3880,
      "mop": 3881,
      "moq": 3882,
      "mor": 3883,
      "mos": 3884,
      "mot": 3885,
      "mou": 3886,
      "mov": 3887,
      "mow": 3888,
      "mox": 3889,
      "moy": 3890,
      "moz": 3891,
      "mpa": 3892,
      "mpb": 3893,
      "mpc": 3894,
      "mpd": 3895,
      "mpe": 3896,
      "mpg": 3897,
      "mph": 3898,
      "mpi": 3899,
      "mpj": 3900,
      "mpk": 3901,
      "mpl": 3902,
      "mpm": 3903,
      "mpn": 3904,
      "mpo": 3905,
      "mpp": 3906,
      "mpq": 3907,
      "mpr": 3908,
      "mps": 3909,
      "mpt": 3910,
      "mpu": 3911,
      "mpv": 3912,
      "mpw": 3913,
      "mpx": 3914,
      "mpy": 3915,
      "mpz": 3916,
      "mqa": 3917,
      "mqb": 3918,
      "mqc": 3919,
      "mqe": 3920,
      "mqf": 3921,
      "mqg": 3922,
      "mqh": 3923,
      "mqi": 3924,
      "mqj": 3925,
      "mqk": 3926,
      "mql": 3927,
      "mqm": 3928,
      "mqn": 3929,
      "mqo": 3930,
      "mqp": 3931,
      "mqq": 3932,
      "mqr": 3933,
      "mqs": 3934,
      "mqt": 3935,
      "mqu": 3936,
      "mqv": 3937,
      "mqw": 3938,
      "mqx": 3939,
      "mqy": 3940,
      "mqz": 3941,
      "mra": 3942,
      "mrb": 3943,
      "mrc": 3944,
      "mrd": 3945,
      "mrf": 3946,
      "mrg": 3947,
      "mrh": 3948,
      "mri": 3949,
      "mrj": 3950,
      "mrk": 3951,
      "mrl": 3952,
      "mrm": 3953,
      "mrn": 3954,
      "mro": 3955,
      "mrp": 3956,
      "mrq": 3957,
      "mrr": 3958,
      "mrs": 3959,
      "mrt": 3960,
      "mru": 3961,
      "mrv": 3962,
      "mrw": 3963,
      "mrx": 3964,
      "mry": 3965,
      "mrz": 3966,
      "msb": 3967,
      "msc": 3968,
      "mse": 3969,
      "msf": 3970,
      "msg": 3971,
      "msh": 3972,
      "msi": 3973,
      "msj": 3974,
      "msk": 3975,
      "msl": 3976,
      "msm": 3977,
      "msn": 3978,
      "mso": 3979,
      "msp": 3980,
      "msq": 3981,
      "mss": 3982,
      "msu": 3983,
      "msv": 3984,
      "msw": 3985,
      "msx": 3986,
      "msy": 3987,
      "msz": 3988,
      "mta": 3989,
      "mtb": 3990,
      "mtc": 3991,
      "mtd": 3992,
      "mte": 3993,
      "mtf": 3994,
      "mtg": 3995,
      "mth": 3996,
      "mti": 3997,
      "mtj": 3998,
      "mtk": 3999,
      "mtl": 4000,
      "mtm": 4001,
      "mtn": 4002,
      "mto": 4003,
      "mtp": 4004,
      "mtq": 4005,
      "mtr": 4006,
      "mts": 4007,
      "mtt": 4008,
      "mtu": 4009,
      "mtv": 4010,
      "mtw": 4011,
      "mtx": 4012,
      "mty": 4013,
      "mua": 4014,
      "mub": 4015,
      "muc": 4016,
      "mud": 4017,
      "mug": 4018,
      "muh": 4019,
      "mui": 4020,
      "muj": 4021,
      "muk": 4022,
      "mum": 4023,
      "muo": 4024,
      "mup": 4025,
      "muq": 4026,
      "mur": 4027,
      "mus": 4028,
      "mut": 4029,
      "muu": 4030,
      "muv": 4031,
      "mux": 4032,
      "muy": 4033,
      "muz": 4034,
      "mva": 4035,
      "mvb": 4036,
      "mvd": 4037,
      "mve": 4038,
      "mvf": 4039,
      "mvg": 4040,
      "mvh": 4041,
      "mvi": 4042,
      "mvk": 4043,
      "mvl": 4044,
      "mvn": 4045,
      "mvo": 4046,
      "mvp": 4047,
      "mvq": 4048,
      "mvr": 4049,
      "mvs": 4050,
      "mvt": 4051,
      "mvu": 4052,
      "mvv": 4053,
      "mvw": 4054,
      "mvx": 4055,
      "mvy": 4056,
      "mvz": 4057,
      "mwa": 4058,
      "mwb": 4059,
      "mwc": 4060,
      "mwe": 4061,
      "mwf": 4062,
      "mwg": 4063,
      "mwh": 4064,
      "mwi": 4065,
      "mwk": 4066,
      "mwl": 4067,
      "mwm": 4068,
      "mwn": 4069,
      "mwo": 4070,
      "mwp": 4071,
      "mwq": 4072,
      "mws": 4073,
      "mwt": 4074,
      "mwu": 4075,
      "mwv": 4076,
      "mww": 4077,
      "mwz": 4078,
      "mxa": 4079,
      "mxb": 4080,
      "mxc": 4081,
      "mxd": 4082,
      "mxe": 4083,
      "mxf": 4084,
      "mxg": 4085,
      "mxh": 4086,
      "mxi": 4087,
      "mxj": 4088,
      "mxk": 4089,
      "mxl": 4090,
      "mxm": 4091,
      "mxn": 4092,
      "mxo": 4093,
      "mxp": 4094,
      "mxq": 4095,
      "mxr": 4096,
      "mxs": 4097,
      "mxt": 4098,
      "mxu": 4099,
      "mxv": 4100,
      "mxw": 4101,
      "mxx": 4102,
      "mxy": 4103,
      "mxz": 4104,
      "mya": 4105,
      "myb": 4106,
      "myc": 4107,
      "mye": 4108,
      "myf": 4109,
      "myg": 4110,
      "myh": 4111,
      "myj": 4112,
      "myk": 4113,
      "myl": 4114,
      "mym": 4115,
      "myo": 4116,
      "myp": 4117,
      "myr": 4118,
      "mys": 4119,
      "myu": 4120,
      "myv": 4121,
      "myw": 4122,
      "myx": 4123,
      "myy": 4124,
      "myz": 4125,
      "mza": 4126,
      "mzb": 4127,
      "mzd": 4128,
      "mze": 4129,
      "mzh": 4130,
      "mzi": 4131,
      "mzj": 4132,
      "mzk": 4133,
      "mzl": 4134,
      "mzm": 4135,
      "mzn": 4136,
      "mzo": 4137,
      "mzp": 4138,
      "mzq": 4139,
      "mzr": 4140,
      "mzs": 4141,
      "mzt": 4142,
      "mzu": 4143,
      "mzv": 4144,
      "mzw": 4145,
      "mzz": 4146,
      "naa": 4147,
      "nab": 4148,
      "nac": 4149,
      "nae": 4150,
      "naf": 4151,
      "nag": 4152,
      "naj": 4153,
      "nak": 4154,
      "nal": 4155,
      "nam": 4156,
      "nan": 4157,
      "nao": 4158,
      "nap": 4159,
      "naq": 4160,
      "nar": 4161,
      "nas": 4162,
      "nat": 4163,
      "nau": 4164,
      "nav": 4165,
      "naw": 4166,
      "nax": 4167,
      "nay": 4168,
      "naz": 4169,
      "nba": 4170,
      "nbb": 4171,
      "nbc": 4172,
      "nbd": 4173,
      "nbe": 4174,
      "nbh": 4175,
      "nbi": 4176,
      "nbj": 4177,
      "nbk": 4178,
      "nbm": 4179,
      "nbn": 4180,
      "nbo": 4181,
      "nbp": 4182,
      "nbq": 4183,
      "nbr": 4184,
      "nbt": 4185,
      "nbu": 4186,
      "nbv": 4187,
      "nbw": 4188,
      "nby": 4189,
      "nca": 4190,
      "ncb": 4191,
      "ncc": 4192,
      "ncd": 4193,
      "nce": 4194,
      "ncf": 4195,
      "ncg": 4196,
      "nch": 4197,
      "nci": 4198,
      "ncj": 4199,
      "nck": 4200,
      "ncl": 4201,
      "ncm": 4202,
      "ncn": 4203,
      "nco": 4204,
      "ncq": 4205,
      "ncr": 4206,
      "nct": 4207,
      "ncu": 4208,
      "ncx": 4209,
      "ncz": 4210,
      "nda": 4211,
      "ndb": 4212,
      "ndc": 4213,
      "ndd": 4214,
      "nde": 4215,
      "ndg": 4216,
      "ndh": 4217,
      "ndi": 4218,
      "ndj": 4219,
      "ndk": 4220,
      "ndl": 4221,
      "ndm": 4222,
      "ndn": 4223,
      "ndo": 4224,
      "ndp": 4225,
      "ndq": 4226,
      "ndr": 4227,
      "nds": 4228,
      "ndt": 4229,
      "ndu": 4230,
      "ndv": 4231,
      "ndw": 4232,
      "ndx": 4233,
      "ndy": 4234,
      "ndz": 4235,
      "nea": 4236,
      "neb": 4237,
      "nec": 4238,
      "nee": 4239,
      "neg": 4240,
      "neh": 4241,
      "nej": 4242,
      "nek": 4243,
      "nem": 4244,
      "nen": 4245,
      "nep": 4246,
      "neq": 4247,
      "ner": 4248,
      "nes": 4249,
      "net": 4250,
      "nev": 4251,
      "new": 4252,
      "nex": 4253,
      "ney": 4254,
      "nez": 4255,
      "nfa": 4256,
      "nfd": 4257,
      "nfl": 4258,
      "nfr": 4259,
      "nfu": 4260,
      "nga": 4261,
      "ngb": 4262,
      "ngc": 4263,
      "ngd": 4264,
      "nge": 4265,
      "ngg": 4266,
      "ngh": 4267,
      "ngi": 4268,
      "ngj": 4269,
      "ngk": 4270,
      "ngl": 4271,
      "ngn": 4272,
      "ngp": 4273,
      "ngq": 4274,
      "ngr": 4275,
      "ngs": 4276,
      "ngt": 4277,
      "ngu": 4278,
      "ngv": 4279,
      "ngw": 4280,
      "ngx": 4281,
      "ngy": 4282,
      "ngz": 4283,
      "nha": 4284,
      "nhb": 4285,
      "nhc": 4286,
      "nhd": 4287,
      "nhe": 4288,
      "nhf": 4289,
      "nhg": 4290,
      "nhh": 4291,
      "nhi": 4292,
      "nhk": 4293,
      "nhm": 4294,
      "nhn": 4295,
      "nho": 4296,
      "nhp": 4297,
      "nhq": 4298,
      "nhr": 4299,
      "nht": 4300,
      "nhu": 4301,
      "nhv": 4302,
      "nhw": 4303,
      "nhx": 4304,
      "nhy": 4305,
      "nhz": 4306,
      "nia": 4307,
      "nib": 4308,
      "nid": 4309,
      "nie": 4310,
      "nif": 4311,
      "nig": 4312,
      "nih": 4313,
      "nii": 4314,
      "nij": 4315,
      "nik": 4316,
      "nil": 4317,
      "nim": 4318,
      "nin": 4319,
      "nio": 4320,
      "niq": 4321,
      "nir": 4322,
      "nis": 4323,
      "nit": 4324,
      "niu": 4325,
      "niv": 4326,
      "niw": 4327,
      "nix": 4328,
      "niy": 4329,
      "niz": 4330,
      "nja": 4331,
      "njb": 4332,
      "njh": 4333,
      "nji": 4334,
      "njj": 4335,
      "njl": 4336,
      "njm": 4337,
      "njn": 4338,
      "njo": 4339,
      "njr": 4340,
      "njs": 4341,
      "nju": 4342,
      "njx": 4343,
      "njy": 4344,
      "njz": 4345,
      "nka": 4346,
      "nkb": 4347,
      "nkc": 4348,
      "nkd": 4349,
      "nke": 4350,
      "nkg": 4351,
      "nkh": 4352,
      "nki": 4353,
      "nkj": 4354,
      "nkk": 4355,
      "nkm": 4356,
      "nkn": 4357,
      "nko": 4358,
      "nkp": 4359,
      "nkq": 4360,
      "nkr": 4361,
      "nks": 4362,
      "nkt": 4363,
      "nku": 4364,
      "nkv": 4365,
      "nkw": 4366,
      "nkx": 4367,
      "nkz": 4368,
      "nla": 4369,
      "nlc": 4370,
      "nld": 4371,
      "nle": 4372,
      "nlg": 4373,
      "nli": 4374,
      "nlj": 4375,
      "nlk": 4376,
      "nll": 4377,
      "nlm": 4378,
      "nlo": 4379,
      "nlu": 4380,
      "nlv": 4381,
      "nlx": 4382,
      "nly": 4383,
      "nlz": 4384,
      "nma": 4385,
      "nmb": 4386,
      "nmc": 4387,
      "nmd": 4388,
      "nme": 4389,
      "nmf": 4390,
      "nmg": 4391,
      "nmh": 4392,
      "nmi": 4393,
      "nmk": 4394,
      "nml": 4395,
      "nmm": 4396,
      "nmn": 4397,
      "nmo": 4398,
      "nmp": 4399,
      "nmq": 4400,
      "nmr": 4401,
      "nms": 4402,
      "nmt": 4403,
      "nmu": 4404,
      "nmv": 4405,
      "nmw": 4406,
      "nmx": 4407,
      "nmy": 4408,
      "nmz": 4409,
      "nna": 4410,
      "nnb": 4411,
      "nnc": 4412,
      "nnd": 4413,
      "nne": 4414,
      "nnf": 4415,
      "nng": 4416,
      "nnh": 4417,
      "nni": 4418,
      "nnj": 4419,
      "nnk": 4420,
      "nnl": 4421,
      "nnm": 4422,
      "nnn": 4423,
      "nnp": 4424,
      "nnq": 4425,
      "nnr": 4426,
      "nnt": 4427,
      "nnu": 4428,
      "nnv": 4429,
      "nnw": 4430,
      "nny": 4431,
      "nnz": 4432,
      "noa": 4433,
      "nob": 4434,
      "noc": 4435,
      "nod": 4436,
      "noe": 4437,
      "nof": 4438,
      "nog": 4439,
      "noh": 4440,
      "noi": 4441,
      "noj": 4442,
      "nok": 4443,
      "non": 4444,
      "nop": 4445,
      "noq": 4446,
      "nor": 4447,
      "nos": 4448,
      "not": 4449,
      "nou": 4450,
      "now": 4451,
      "noy": 4452,
      "noz": 4453,
      "npa": 4454,
      "nph": 4455,
      "npi": 4456,
      "npl": 4457,
      "npn": 4458,
      "npo": 4459,
      "nps": 4460,
      "npy": 4461,
      "nqg": 4462,
      "nqk": 4463,
      "nql": 4464,
      "nqm": 4465,
      "nqn": 4466,
      "nqt": 4467,
      "nra": 4468,
      "nrb": 4469,
      "nrc": 4470,
      "nre": 4471,
      "nrf": 4472,
      "nrg": 4473,
      "nri": 4474,
      "nrk": 4475,
      "nrl": 4476,
      "nrm": 4477,
      "nrt": 4478,
      "nru": 4479,
      "nrz": 4480,
      "nsa": 4481,
      "nsb": 4482,
      "nsd": 4483,
      "nse": 4484,
      "nsf": 4485,
      "nsg": 4486,
      "nsh": 4487,
      "nsk": 4488,
      "nsm": 4489,
      "nsn": 4490,
      "nso": 4491,
      "nsq": 4492,
      "nss": 4493,
      "nst": 4494,
      "nsu": 4495,
      "nsw": 4496,
      "nsx": 4497,
      "nsy": 4498,
      "nsz": 4499,
      "ntd": 4500,
      "nte": 4501,
      "nti": 4502,
      "ntj": 4503,
      "ntk": 4504,
      "ntm": 4505,
      "nto": 4506,
      "ntp": 4507,
      "ntr": 4508,
      "ntu": 4509,
      "ntw": 4510,
      "nty": 4511,
      "ntz": 4512,
      "nua": 4513,
      "nuc": 4514,
      "nud": 4515,
      "nue": 4516,
      "nuf": 4517,
      "nug": 4518,
      "nuh": 4519,
      "nui": 4520,
      "nuj": 4521,
      "nuk": 4522,
      "nul": 4523,
      "num": 4524,
      "nun": 4525,
      "nuo": 4526,
      "nup": 4527,
      "nuq": 4528,
      "nur": 4529,
      "nus": 4530,
      "nut": 4531,
      "nuu": 4532,
      "nuv": 4533,
      "nuw": 4534,
      "nux": 4535,
      "nuy": 4536,
      "nuz": 4537,
      "nvh": 4538,
      "nvm": 4539,
      "nvo": 4540,
      "nwa": 4541,
      "nwb": 4542,
      "nwe": 4543,
      "nwi": 4544,
      "nwm": 4545,
      "nwo": 4546,
      "nwr": 4547,
      "nxa": 4548,
      "nxd": 4549,
      "nxe": 4550,
      "nxg": 4551,
      "nxi": 4552,
      "nxl": 4553,
      "nxn": 4554,
      "nxo": 4555,
      "nxq": 4556,
      "nxr": 4557,
      "nxx": 4558,
      "nya": 4559,
      "nyb": 4560,
      "nyc": 4561,
      "nyd": 4562,
      "nye": 4563,
      "nyf": 4564,
      "nyg": 4565,
      "nyh": 4566,
      "nyi": 4567,
      "nyj": 4568,
      "nyk": 4569,
      "nyl": 4570,
      "nym": 4571,
      "nyn": 4572,
      "nyo": 4573,
      "nyp": 4574,
      "nyq": 4575,
      "nyr": 4576,
      "nys": 4577,
      "nyt": 4578,
      "nyu": 4579,
      "nyv": 4580,
      "nyw": 4581,
      "nyx": 4582,
      "nyy": 4583,
      "nza": 4584,
      "nzb": 4585,
      "nzd": 4586,
      "nzi": 4587,
      "nzk": 4588,
      "nzm": 4589,
      "nzu": 4590,
      "nzy": 4591,
      "nzz": 4592,
      "oaa": 4593,
      "oac": 4594,
      "oar": 4595,
      "obi": 4596,
      "obl": 4597,
      "obo": 4598,
      "obr": 4599,
      "obu": 4600,
      "oca": 4601,
      "och": 4602,
      "oci": 4603,
      "ocu": 4604,
      "odk": 4605,
      "odt": 4606,
      "odu": 4607,
      "ofo": 4608,
      "ofs": 4609,
      "ofu": 4610,
      "ogb": 4611,
      "ogc": 4612,
      "oge": 4613,
      "ogg": 4614,
      "ogo": 4615,
      "ogu": 4616,
      "oia": 4617,
      "oin": 4618,
      "ojb": 4619,
      "ojc": 4620,
      "ojg": 4621,
      "ojp": 4622,
      "ojs": 4623,
      "ojv": 4624,
      "ojw": 4625,
      "oka": 4626,
      "okb": 4627,
      "okd": 4628,
      "oke": 4629,
      "okh": 4630,
      "oki": 4631,
      "okj": 4632,
      "okk": 4633,
      "okn": 4634,
      "okr": 4635,
      "oks": 4636,
      "oku": 4637,
      "okv": 4638,
      "okx": 4639,
      "ola": 4640,
      "old": 4641,
      "ole": 4642,
      "olm": 4643,
      "olo": 4644,
      "olr": 4645,
      "olu": 4646,
      "oma": 4647,
      "omb": 4648,
      "omc": 4649,
      "omg": 4650,
      "omi": 4651,
      "omk": 4652,
      "oml": 4653,
      "omo": 4654,
      "omr": 4655,
      "omt": 4656,
      "omu": 4657,
      "omw": 4658,
      "omx": 4659,
      "ona": 4660,
      "onb": 4661,
      "one": 4662,
      "ong": 4663,
      "oni": 4664,
      "onj": 4665,
      "onk": 4666,
      "onn": 4667,
      "ono": 4668,
      "onp": 4669,
      "onr": 4670,
      "ons": 4671,
      "onu": 4672,
      "onw": 4673,
      "ood": 4674,
      "oog": 4675,
      "oon": 4676,
      "oor": 4677,
      "oos": 4678,
      "opa": 4679,
      "opk": 4680,
      "opm": 4681,
      "opo": 4682,
      "opt": 4683,
      "opy": 4684,
      "ora": 4685,
      "orc": 4686,
      "ore": 4687,
      "org": 4688,
      "orh": 4689,
      "orn": 4690,
      "oro": 4691,
      "orr": 4692,
      "ors": 4693,
      "ort": 4694,
      "oru": 4695,
      "orv": 4696,
      "orw": 4697,
      "orx": 4698,
      "ory": 4699,
      "orz": 4700,
      "osa": 4701,
      "osc": 4702,
      "osi": 4703,
      "oso": 4704,
      "osp": 4705,
      "oss": 4706,
      "ost": 4707,
      "osu": 4708,
      "osx": 4709,
      "otd": 4710,
      "ote": 4711,
      "oti": 4712,
      "otl": 4713,
      "otm": 4714,
      "otn": 4715,
      "otq": 4716,
      "otr": 4717,
      "ots": 4718,
      "ott": 4719,
      "otu": 4720,
      "otw": 4721,
      "otx": 4722,
      "oty": 4723,
      "otz": 4724,
      "oua": 4725,
      "oub": 4726,
      "oue": 4727,
      "oui": 4728,
      "oum": 4729,
      "owi": 4730,
      "owl": 4731,
      "oyb": 4732,
      "oyd": 4733,
      "oym": 4734,
      "oyy": 4735,
      "ozm": 4736,
      "pab": 4737,
      "pac": 4738,
      "pad": 4739,
      "pae": 4740,
      "paf": 4741,
      "pag": 4742,
      "pah": 4743,
      "pai": 4744,
      "pak": 4745,
      "pal": 4746,
      "pam": 4747,
      "pan": 4748,
      "pao": 4749,
      "pap": 4750,
      "paq": 4751,
      "par": 4752,
      "pas": 4753,
      "pau": 4754,
      "pav": 4755,
      "paw": 4756,
      "pay": 4757,
      "paz": 4758,
      "pbb": 4759,
      "pbc": 4760,
      "pbe": 4761,
      "pbf": 4762,
      "pbg": 4763,
      "pbh": 4764,
      "pbi": 4765,
      "pbl": 4766,
      "pbn": 4767,
      "pbo": 4768,
      "pbp": 4769,
      "pbr": 4770,
      "pbs": 4771,
      "pbt": 4772,
      "pbu": 4773,
      "pbv": 4774,
      "pby": 4775,
      "pca": 4776,
      "pcb": 4777,
      "pcc": 4778,
      "pcd": 4779,
      "pce": 4780,
      "pcf": 4781,
      "pcg": 4782,
      "pci": 4783,
      "pcj": 4784,
      "pck": 4785,
      "pcl": 4786,
      "pcm": 4787,
      "pcn": 4788,
      "pcp": 4789,
      "pcw": 4790,
      "pda": 4791,
      "pdc": 4792,
      "pdi": 4793,
      "pdn": 4794,
      "pdo": 4795,
      "pdt": 4796,
      "pdu": 4797,
      "pea": 4798,
      "peb": 4799,
      "ped": 4800,
      "pee": 4801,
      "pef": 4802,
      "peg": 4803,
      "peh": 4804,
      "pei": 4805,
      "pej": 4806,
      "pek": 4807,
      "pel": 4808,
      "pem": 4809,
      "peo": 4810,
      "pep": 4811,
      "peq": 4812,
      "pes": 4813,
      "pev": 4814,
      "pex": 4815,
      "pey": 4816,
      "pez": 4817,
      "pfa": 4818,
      "pfe": 4819,
      "pfl": 4820,
      "pga": 4821,
      "pgg": 4822,
      "pgi": 4823,
      "pgk": 4824,
      "pgs": 4825,
      "pgu": 4826,
      "pha": 4827,
      "phd": 4828,
      "phg": 4829,
      "phh": 4830,
      "phk": 4831,
      "phl": 4832,
      "phm": 4833,
      "phn": 4834,
      "pho": 4835,
      "phq": 4836,
      "phr": 4837,
      "pht": 4838,
      "phu": 4839,
      "phv": 4840,
      "pia": 4841,
      "pib": 4842,
      "pic": 4843,
      "pid": 4844,
      "pie": 4845,
      "pif": 4846,
      "pih": 4847,
      "pii": 4848,
      "pil": 4849,
      "pim": 4850,
      "pin": 4851,
      "pio": 4852,
      "pip": 4853,
      "pir": 4854,
      "pis": 4855,
      "pit": 4856,
      "piu": 4857,
      "piv": 4858,
      "piw": 4859,
      "pix": 4860,
      "piy": 4861,
      "piz": 4862,
      "pjt": 4863,
      "pkb": 4864,
      "pkg": 4865,
      "pkh": 4866,
      "pkn": 4867,
      "pko": 4868,
      "pkp": 4869,
      "pkr": 4870,
      "pkt": 4871,
      "pku": 4872,
      "pla": 4873,
      "plb": 4874,
      "plc": 4875,
      "ple": 4876,
      "plg": 4877,
      "plh": 4878,
      "pli": 4879,
      "plj": 4880,
      "plk": 4881,
      "pll": 4882,
      "pln": 4883,
      "plo": 4884,
      "plq": 4885,
      "plr": 4886,
      "pls": 4887,
      "plt": 4888,
      "plu": 4889,
      "plv": 4890,
      "plw": 4891,
      "ply": 4892,
      "plz": 4893,
      "pma": 4894,
      "pmb": 4895,
      "pmd": 4896,
      "pme": 4897,
      "pmf": 4898,
      "pmh": 4899,
      "pmi": 4900,
      "pmj": 4901,
      "pmm": 4902,
      "pmn": 4903,
      "pmo": 4904,
      "pmq": 4905,
      "pmr": 4906,
      "pms": 4907,
      "pmt": 4908,
      "pmw": 4909,
      "pmx": 4910,
      "pmy": 4911,
      "pmz": 4912,
      "pna": 4913,
      "pnb": 4914,
      "pnc": 4915,
      "pnd": 4916,
      "pne": 4917,
      "png": 4918,
      "pnh": 4919,
      "pni": 4920,
      "pnj": 4921,
      "pnk": 4922,
      "pnl": 4923,
      "pnm": 4924,
      "pnn": 4925,
      "pno": 4926,
      "pnp": 4927,
      "pnq": 4928,
      "pnr": 4929,
      "pns": 4930,
      "pnt": 4931,
      "pnu": 4932,
      "pnv": 4933,
      "pnw": 4934,
      "pnx": 4935,
      "pny": 4936,
      "pnz": 4937,
      "poc": 4938,
      "poe": 4939,
      "pof": 4940,
      "pog": 4941,
      "poh": 4942,
      "poi": 4943,
      "pol": 4944,
      "pom": 4945,
      "pon": 4946,
      "poo": 4947,
      "pop": 4948,
      "poq": 4949,
      "por": 4950,
      "pos": 4951,
      "pot": 4952,
      "pov": 4953,
      "pow": 4954,
      "pox": 4955,
      "poy": 4956,
      "ppe": 4957,
      "ppi": 4958,
      "ppk": 4959,
      "ppl": 4960,
      "ppm": 4961,
      "ppn": 4962,
      "ppo": 4963,
      "ppp": 4964,
      "ppq": 4965,
      "pps": 4966,
      "ppt": 4967,
      "ppu": 4968,
      "pqa": 4969,
      "pqm": 4970,
      "prc": 4971,
      "pre": 4972,
      "prf": 4973,
      "prg": 4974,
      "prh": 4975,
      "pri": 4976,
      "prk": 4977,
      "prm": 4978,
      "prn": 4979,
      "pro": 4980,
      "prq": 4981,
      "prr": 4982,
      "prs": 4983,
      "prt": 4984,
      "pru": 4985,
      "prw": 4986,
      "prx": 4987,
      "psa": 4988,
      "pse": 4989,
      "psh": 4990,
      "psi": 4991,
      "psm": 4992,
      "psn": 4993,
      "psq": 4994,
      "pss": 4995,
      "pst": 4996,
      "psu": 4997,
      "psw": 4998,
      "psy": 4999,
      "pta": 5000,
      "pth": 5001,
      "pti": 5002,
      "ptn": 5003,
      "pto": 5004,
      "ptp": 5005,
      "ptr": 5006,
      "ptt": 5007,
      "ptu": 5008,
      "ptv": 5009,
      "ptw": 5010,
      "pty": 5011,
      "pua": 5012,
      "pub": 5013,
      "pud": 5014,
      "pue": 5015,
      "puf": 5016,
      "pug": 5017,
      "pui": 5018,
      "puj": 5019,
      "pum": 5020,
      "puo": 5021,
      "pup": 5022,
      "puq": 5023,
      "pur": 5024,
      "puu": 5025,
      "puw": 5026,
      "pux": 5027,
      "puy": 5028,
      "pwa": 5029,
      "pwb": 5030,
      "pwg": 5031,
      "pwi": 5032,
      "pwm": 5033,
      "pwn": 5034,
      "pwo": 5035,
      "pwr": 5036,
      "pww": 5037,
      "pye": 5038,
      "pym": 5039,
      "pyn": 5040,
      "pyu": 5041,
      "pyx": 5042,
      "pyy": 5043,
      "pzn": 5044,
      "qua": 5045,
      "qub": 5046,
      "quc": 5047,
      "qud": 5048,
      "quf": 5049,
      "qug": 5050,
      "quh": 5051,
      "qui": 5052,
      "quk": 5053,
      "qul": 5054,
      "qum": 5055,
      "qun": 5056,
      "qup": 5057,
      "qur": 5058,
      "qus": 5059,
      "quv": 5060,
      "quw": 5061,
      "qux": 5062,
      "quy": 5063,
      "quz": 5064,
      "qva": 5065,
      "qvc": 5066,
      "qve": 5067,
      "qvh": 5068,
      "qvi": 5069,
      "qvj": 5070,
      "qvl": 5071,
      "qvm": 5072,
      "qvn": 5073,
      "qvo": 5074,
      "qvp": 5075,
      "qvs": 5076,
      "qvw": 5077,
      "qvy": 5078,
      "qvz": 5079,
      "qwa": 5080,
      "qwc": 5081,
      "qwh": 5082,
      "qws": 5083,
      "qwt": 5084,
      "qxa": 5085,
      "qxc": 5086,
      "qxh": 5087,
      "qxl": 5088,
      "qxn": 5089,
      "qxo": 5090,
      "qxp": 5091,
      "qxq": 5092,
      "qxr": 5093,
      "qxs": 5094,
      "qxt": 5095,
      "qxu": 5096,
      "qxw": 5097,
      "qyp": 5098,
      "raa": 5099,
      "rab": 5100,
      "rac": 5101,
      "rad": 5102,
      "raf": 5103,
      "rag": 5104,
      "rah": 5105,
      "rai": 5106,
      "rak": 5107,
      "ral": 5108,
      "ram": 5109,
      "ran": 5110,
      "rao": 5111,
      "rap": 5112,
      "raq": 5113,
      "rar": 5114,
      "ras": 5115,
      "rat": 5116,
      "rau": 5117,
      "rav": 5118,
      "raw": 5119,
      "rax": 5120,
      "ray": 5121,
      "raz": 5122,
      "rbb": 5123,
      "rcf": 5124,
      "rdb": 5125,
      "rea": 5126,
      "reb": 5127,
      "ree": 5128,
      "reg": 5129,
      "rei": 5130,
      "rej": 5131,
      "rel": 5132,
      "rem": 5133,
      "ren": 5134,
      "res": 5135,
      "ret": 5136,
      "rey": 5137,
      "rga": 5138,
      "rge": 5139,
      "rgk": 5140,
      "rgn": 5141,
      "rgr": 5142,
      "rgs": 5143,
      "rgu": 5144,
      "rhg": 5145,
      "rhp": 5146,
      "ria": 5147,
      "rif": 5148,
      "ril": 5149,
      "rim": 5150,
      "rin": 5151,
      "rir": 5152,
      "rit": 5153,
      "riu": 5154,
      "rjg": 5155,
      "rji": 5156,
      "rjs": 5157,
      "rka": 5158,
      "rkb": 5159,
      "rkh": 5160,
      "rki": 5161,
      "rkm": 5162,
      "rkt": 5163,
      "rma": 5164,
      "rmb": 5165,
      "rmc": 5166,
      "rme": 5167,
      "rmf": 5168,
      "rmh": 5169,
      "rmi": 5170,
      "rmk": 5171,
      "rml": 5172,
      "rmm": 5173,
      "rmn": 5174,
      "rmo": 5175,
      "rmp": 5176,
      "rmq": 5177,
      "rmt": 5178,
      "rmw": 5179,
      "rmx": 5180,
      "rmy": 5181,
      "rmz": 5182,
      "rnd": 5183,
      "rng": 5184,
      "rnl": 5185,
      "rnn": 5186,
      "rnp": 5187,
      "rnr": 5188,
      "rnw": 5189,
      "rob": 5190,
      "roc": 5191,
      "rod": 5192,
      "roe": 5193,
      "rof": 5194,
      "rog": 5195,
      "roh": 5196,
      "rol": 5197,
      "ron": 5198,
      "roo": 5199,
      "rop": 5200,
      "ror": 5201,
      "rou": 5202,
      "row": 5203,
      "rpn": 5204,
      "rpt": 5205,
      "rri": 5206,
      "rro": 5207,
      "rth": 5208,
      "rtm": 5209,
      "rtw": 5210,
      "rub": 5211,
      "ruc": 5212,
      "rue": 5213,
      "ruf": 5214,
      "rug": 5215,
      "ruh": 5216,
      "ruk": 5217,
      "run": 5218,
      "ruo": 5219,
      "rup": 5220,
      "ruq": 5221,
      "rus": 5222,
      "rut": 5223,
      "ruu": 5224,
      "rwa": 5225,
      "rwk": 5226,
      "rwm": 5227,
      "rwo": 5228,
      "rwr": 5229,
      "rxd": 5230,
      "rxw": 5231,
      "ryn": 5232,
      "rys": 5233,
      "ryu": 5234,
      "rzh": 5235,
      "saa": 5236,
      "sab": 5237,
      "sac": 5238,
      "sad": 5239,
      "sae": 5240,
      "saf": 5241,
      "sag": 5242,
      "sah": 5243,
      "saj": 5244,
      "sak": 5245,
      "sam": 5246,
      "san": 5247,
      "sao": 5248,
      "saq": 5249,
      "sar": 5250,
      "sas": 5251,
      "sat": 5252,
      "sau": 5253,
      "sav": 5254,
      "saw": 5255,
      "sax": 5256,
      "say": 5257,
      "saz": 5258,
      "sba": 5259,
      "sbb": 5260,
      "sbc": 5261,
      "sbd": 5262,
      "sbe": 5263,
      "sbf": 5264,
      "sbg": 5265,
      "sbh": 5266,
      "sbi": 5267,
      "sbj": 5268,
      "sbk": 5269,
      "sbl": 5270,
      "sbm": 5271,
      "sbn": 5272,
      "sbo": 5273,
      "sbp": 5274,
      "sbq": 5275,
      "sbr": 5276,
      "sbs": 5277,
      "sbt": 5278,
      "sbu": 5279,
      "sbw": 5280,
      "sbx": 5281,
      "sby": 5282,
      "sbz": 5283,
      "scb": 5284,
      "sce": 5285,
      "scf": 5286,
      "scg": 5287,
      "sch": 5288,
      "sci": 5289,
      "sck": 5290,
      "scl": 5291,
      "scn": 5292,
      "sco": 5293,
      "scp": 5294,
      "scq": 5295,
      "scs": 5296,
      "sct": 5297,
      "scu": 5298,
      "scv": 5299,
      "scw": 5300,
      "sda": 5301,
      "sdb": 5302,
      "sdc": 5303,
      "sde": 5304,
      "sdf": 5305,
      "sdg": 5306,
      "sdh": 5307,
      "sdj": 5308,
      "sdk": 5309,
      "sdn": 5310,
      "sdo": 5311,
      "sdp": 5312,
      "sdr": 5313,
      "sds": 5314,
      "sdu": 5315,
      "sdx": 5316,
      "sdz": 5317,
      "sea": 5318,
      "seb": 5319,
      "sec": 5320,
      "sed": 5321,
      "see": 5322,
      "sef": 5323,
      "seg": 5324,
      "seh": 5325,
      "sei": 5326,
      "sej": 5327,
      "sek": 5328,
      "sel": 5329,
      "sen": 5330,
      "seo": 5331,
      "sep": 5332,
      "seq": 5333,
      "ser": 5334,
      "ses": 5335,
      "set": 5336,
      "seu": 5337,
      "sev": 5338,
      "sew": 5339,
      "sey": 5340,
      "sez": 5341,
      "sfe": 5342,
      "sfm": 5343,
      "sfw": 5344,
      "sga": 5345,
      "sgb": 5346,
      "sgc": 5347,
      "sgd": 5348,
      "sge": 5349,
      "sgh": 5350,
      "sgi": 5351,
      "sgk": 5352,
      "sgm": 5353,
      "sgp": 5354,
      "sgr": 5355,
      "sgt": 5356,
      "sgu": 5357,
      "sgw": 5358,
      "sgy": 5359,
      "sgz": 5360,
      "sha": 5361,
      "shb": 5362,
      "shc": 5363,
      "shd": 5364,
      "she": 5365,
      "shg": 5366,
      "shh": 5367,
      "shi": 5368,
      "shj": 5369,
      "shk": 5370,
      "shl": 5371,
      "shm": 5372,
      "shn": 5373,
      "sho": 5374,
      "shp": 5375,
      "shq": 5376,
      "shr": 5377,
      "shs": 5378,
      "sht": 5379,
      "shu": 5380,
      "shv": 5381,
      "shw": 5382,
      "shx": 5383,
      "shy": 5384,
      "shz": 5385,
      "sia": 5386,
      "sib": 5387,
      "sid": 5388,
      "sie": 5389,
      "sif": 5390,
      "sig": 5391,
      "sih": 5392,
      "sii": 5393,
      "sij": 5394,
      "sil": 5395,
      "sim": 5396,
      "sin": 5397,
      "sip": 5398,
      "siq": 5399,
      "sir": 5400,
      "sis": 5401,
      "siu": 5402,
      "siv": 5403,
      "siw": 5404,
      "six": 5405,
      "siy": 5406,
      "siz": 5407,
      "sja": 5408,
      "sjb": 5409,
      "sjd": 5410,
      "sje": 5411,
      "sjg": 5412,
      "sjk": 5413,
      "sjl": 5414,
      "sjm": 5415,
      "sjo": 5416,
      "sjp": 5417,
      "sjr": 5418,
      "sjs": 5419,
      "sjt": 5420,
      "sju": 5421,
      "sjw": 5422,
      "ska": 5423,
      "skb": 5424,
      "skc": 5425,
      "skd": 5426,
      "ske": 5427,
      "skf": 5428,
      "skg": 5429,
      "skh": 5430,
      "ski": 5431,
      "skj": 5432,
      "skm": 5433,
      "skn": 5434,
      "sko": 5435,
      "skp": 5436,
      "skq": 5437,
      "skr": 5438,
      "sks": 5439,
      "skt": 5440,
      "sku": 5441,
      "skv": 5442,
      "skw": 5443,
      "skx": 5444,
      "sky": 5445,
      "skz": 5446,
      "slc": 5447,
      "sld": 5448,
      "sle": 5449,
      "slg": 5450,
      "slh": 5451,
      "sli": 5452,
      "slk": 5453,
      "sll": 5454,
      "slm": 5455,
      "sln": 5456,
      "slp": 5457,
      "slq": 5458,
      "slr": 5459,
      "slt": 5460,
      "slu": 5461,
      "slv": 5462,
      "slw": 5463,
      "slx": 5464,
      "sly": 5465,
      "slz": 5466,
      "sma": 5467,
      "smb": 5468,
      "smc": 5469,
      "smd": 5470,
      "sme": 5471,
      "smf": 5472,
      "smg": 5473,
      "smh": 5474,
      "smj": 5475,
      "smk": 5476,
      "sml": 5477,
      "smm": 5478,
      "smn": 5479,
      "smo": 5480,
      "smp": 5481,
      "smq": 5482,
      "smr": 5483,
      "sms": 5484,
      "smt": 5485,
      "smu": 5486,
      "smv": 5487,
      "smw": 5488,
      "smx": 5489,
      "smy": 5490,
      "smz": 5491,
      "sna": 5492,
      "snb": 5493,
      "snc": 5494,
      "snd": 5495,
      "sne": 5496,
      "snf": 5497,
      "sng": 5498,
      "sni": 5499,
      "snj": 5500,
      "snk": 5501,
      "snl": 5502,
      "snm": 5503,
      "snn": 5504,
      "sno": 5505,
      "snp": 5506,
      "snq": 5507,
      "snr": 5508,
      "sns": 5509,
      "snu": 5510,
      "snv": 5511,
      "snw": 5512,
      "snx": 5513,
      "sny": 5514,
      "snz": 5515,
      "soa": 5516,
      "sob": 5517,
      "soc": 5518,
      "sod": 5519,
      "soe": 5520,
      "sog": 5521,
      "soh": 5522,
      "soi": 5523,
      "soj": 5524,
      "sok": 5525,
      "sol": 5526,
      "som": 5527,
      "soo": 5528,
      "sop": 5529,
      "soq": 5530,
      "sor": 5531,
      "sos": 5532,
      "sot": 5533,
      "sou": 5534,
      "sov": 5535,
      "sow": 5536,
      "sox": 5537,
      "soy": 5538,
      "soz": 5539,
      "spa": 5540,
      "spb": 5541,
      "spc": 5542,
      "spd": 5543,
      "spe": 5544,
      "spg": 5545,
      "spi": 5546,
      "spk": 5547,
      "spl": 5548,
      "spm": 5549,
      "spn": 5550,
      "spo": 5551,
      "spp": 5552,
      "spq": 5553,
      "spr": 5554,
      "sps": 5555,
      "spt": 5556,
      "spu": 5557,
      "spv": 5558,
      "spy": 5559,
      "sqa": 5560,
      "sqh": 5561,
      "sqm": 5562,
      "sqn": 5563,
      "sqo": 5564,
      "sqq": 5565,
      "sqt": 5566,
      "squ": 5567,
      "sra": 5568,
      "srb": 5569,
      "src": 5570,
      "sre": 5571,
      "srf": 5572,
      "srg": 5573,
      "srh": 5574,
      "sri": 5575,
      "srk": 5576,
      "srl": 5577,
      "srm": 5578,
      "srn": 5579,
      "sro": 5580,
      "srp": 5581,
      "srq": 5582,
      "srr": 5583,
      "srs": 5584,
      "srt": 5585,
      "sru": 5586,
      "srv": 5587,
      "srw": 5588,
      "srx": 5589,
      "sry": 5590,
      "srz": 5591,
      "ssb": 5592,
      "ssc": 5593,
      "ssd": 5594,
      "sse": 5595,
      "ssf": 5596,
      "ssg": 5597,
      "ssh": 5598,
      "ssi": 5599,
      "ssj": 5600,
      "ssk": 5601,
      "ssl": 5602,
      "ssm": 5603,
      "ssn": 5604,
      "sso": 5605,
      "ssq": 5606,
      "sss": 5607,
      "sst": 5608,
      "ssu": 5609,
      "ssv": 5610,
      "ssw": 5611,
      "ssx": 5612,
      "ssy": 5613,
      "ssz": 5614,
      "stb": 5615,
      "ste": 5616,
      "stf": 5617,
      "stg": 5618,
      "sti": 5619,
      "stj": 5620,
      "stk": 5621,
      "stl": 5622,
      "stm": 5623,
      "stn": 5624,
      "sto": 5625,
      "stp": 5626,
      "stq": 5627,
      "str": 5628,
      "sts": 5629,
      "stt": 5630,
      "stu": 5631,
      "stv": 5632,
      "stw": 5633,
      "sty": 5634,
      "sua": 5635,
      "sub": 5636,
      "suc": 5637,
      "sue": 5638,
      "sug": 5639,
      "sui": 5640,
      "suj": 5641,
      "suk": 5642,
      "sun": 5643,
      "suo": 5644,
      "suq": 5645,
      "sur": 5646,
      "sus": 5647,
      "sut": 5648,
      "suv": 5649,
      "suw": 5650,
      "sux": 5651,
      "suy": 5652,
      "suz": 5653,
      "sva": 5654,
      "svb": 5655,
      "svc": 5656,
      "sve": 5657,
      "svm": 5658,
      "svs": 5659,
      "swb": 5660,
      "swc": 5661,
      "swe": 5662,
      "swf": 5663,
      "swg": 5664,
      "swh": 5665,
      "swi": 5666,
      "swj": 5667,
      "swk": 5668,
      "swm": 5669,
      "swn": 5670,
      "swo": 5671,
      "swp": 5672,
      "swq": 5673,
      "swr": 5674,
      "sws": 5675,
      "swt": 5676,
      "swu": 5677,
      "swv": 5678,
      "sww": 5679,
      "swx": 5680,
      "swy": 5681,
      "sxb": 5682,
      "sxe": 5683,
      "sxg": 5684,
      "sxk": 5685,
      "sxn": 5686,
      "sxr": 5687,
      "sxs": 5688,
      "sxu": 5689,
      "sxw": 5690,
      "sya": 5691,
      "syb": 5692,
      "syc": 5693,
      "syi": 5694,
      "syk": 5695,
      "syl": 5696,
      "sym": 5697,
      "syn": 5698,
      "syo": 5699,
      "sys": 5700,
      "syw": 5701,
      "syx": 5702,
      "sza": 5703,
      "szb": 5704,
      "szc": 5705,
      "sze": 5706,
      "szg": 5707,
      "szl": 5708,
      "szn": 5709,
      "szp": 5710,
      "szv": 5711,
      "szw": 5712,
      "szy": 5713,
      "taa": 5714,
      "tab": 5715,
      "tac": 5716,
      "tad": 5717,
      "tae": 5718,
      "taf": 5719,
      "tag": 5720,
      "tah": 5721,
      "taj": 5722,
      "tak": 5723,
      "tal": 5724,
      "tam": 5725,
      "tan": 5726,
      "tao": 5727,
      "tap": 5728,
      "taq": 5729,
      "tar": 5730,
      "tat": 5731,
      "tau": 5732,
      "tav": 5733,
      "taw": 5734,
      "tax": 5735,
      "tay": 5736,
      "taz": 5737,
      "tba": 5738,
      "tbc": 5739,
      "tbd": 5740,
      "tbe": 5741,
      "tbf": 5742,
      "tbg": 5743,
      "tbh": 5744,
      "tbi": 5745,
      "tbj": 5746,
      "tbk": 5747,
      "tbl": 5748,
      "tbm": 5749,
      "tbn": 5750,
      "tbo": 5751,
      "tbp": 5752,
      "tbr": 5753,
      "tbs": 5754,
      "tbt": 5755,
      "tbu": 5756,
      "tbv": 5757,
      "tbw": 5758,
      "tbx": 5759,
      "tby": 5760,
      "tbz": 5761,
      "tca": 5762,
      "tcb": 5763,
      "tcc": 5764,
      "tcd": 5765,
      "tce": 5766,
      "tcf": 5767,
      "tcg": 5768,
      "tch": 5769,
      "tci": 5770,
      "tck": 5771,
      "tcl": 5772,
      "tcm": 5773,
      "tcn": 5774,
      "tco": 5775,
      "tcp": 5776,
      "tcq": 5777,
      "tcs": 5778,
      "tct": 5779,
      "tcu": 5780,
      "tcw": 5781,
      "tcx": 5782,
      "tcy": 5783,
      "tcz": 5784,
      "tda": 5785,
      "tdb": 5786,
      "tdc": 5787,
      "tdd": 5788,
      "tde": 5789,
      "tdf": 5790,
      "tdg": 5791,
      "tdh": 5792,
      "tdi": 5793,
      "tdj": 5794,
      "tdk": 5795,
      "tdl": 5796,
      "tdm": 5797,
      "tdn": 5798,
      "tdo": 5799,
      "tdq": 5800,
      "tdr": 5801,
      "tds": 5802,
      "tdt": 5803,
      "tdv": 5804,
      "tdx": 5805,
      "tdy": 5806,
      "tea": 5807,
      "tec": 5808,
      "ted": 5809,
      "tee": 5810,
      "tef": 5811,
      "teg": 5812,
      "teh": 5813,
      "tei": 5814,
      "tek": 5815,
      "tel": 5816,
      "tem": 5817,
      "ten": 5818,
      "teo": 5819,
      "tep": 5820,
      "teq": 5821,
      "ter": 5822,
      "tes": 5823,
      "tet": 5824,
      "teu": 5825,
      "tev": 5826,
      "tew": 5827,
      "tex": 5828,
      "tey": 5829,
      "tez": 5830,
      "tfi": 5831,
      "tfn": 5832,
      "tfo": 5833,
      "tfr": 5834,
      "tft": 5835,
      "tga": 5836,
      "tgb": 5837,
      "tgc": 5838,
      "tgd": 5839,
      "tge": 5840,
      "tgf": 5841,
      "tgh": 5842,
      "tgi": 5843,
      "tgj": 5844,
      "tgk": 5845,
      "tgl": 5846,
      "tgn": 5847,
      "tgo": 5848,
      "tgp": 5849,
      "tgq": 5850,
      "tgs": 5851,
      "tgt": 5852,
      "tgu": 5853,
      "tgw": 5854,
      "tgx": 5855,
      "tgy": 5856,
      "tgz": 5857,
      "tha": 5858,
      "thd": 5859,
      "the": 5860,
      "thf": 5861,
      "thh": 5862,
      "thi": 5863,
      "thk": 5864,
      "thl": 5865,
      "thm": 5866,
      "thn": 5867,
      "thp": 5868,
      "thq": 5869,
      "thr": 5870,
      "ths": 5871,
      "tht": 5872,
      "thu": 5873,
      "thv": 5874,
      "thy": 5875,
      "thz": 5876,
      "tia": 5877,
      "tic": 5878,
      "tif": 5879,
      "tig": 5880,
      "tih": 5881,
      "tii": 5882,
      "tij": 5883,
      "tik": 5884,
      "til": 5885,
      "tim": 5886,
      "tin": 5887,
      "tio": 5888,
      "tip": 5889,
      "tiq": 5890,
      "tir": 5891,
      "tis": 5892,
      "tit": 5893,
      "tiu": 5894,
      "tiv": 5895,
      "tiw": 5896,
      "tix": 5897,
      "tiy": 5898,
      "tiz": 5899,
      "tja": 5900,
      "tjg": 5901,
      "tji": 5902,
      "tjj": 5903,
      "tjl": 5904,
      "tjm": 5905,
      "tjn": 5906,
      "tjo": 5907,
      "tjp": 5908,
      "tjs": 5909,
      "tju": 5910,
      "tkb": 5911,
      "tkd": 5912,
      "tke": 5913,
      "tkg": 5914,
      "tkl": 5915,
      "tkm": 5916,
      "tkn": 5917,
      "tkp": 5918,
      "tkq": 5919,
      "tkr": 5920,
      "tks": 5921,
      "tkt": 5922,
      "tku": 5923,
      "tkv": 5924,
      "tkw": 5925,
      "tkx": 5926,
      "tkz": 5927,
      "tla": 5928,
      "tlb": 5929,
      "tlc": 5930,
      "tld": 5931,
      "tlf": 5932,
      "tlg": 5933,
      "tli": 5934,
      "tlj": 5935,
      "tlk": 5936,
      "tll": 5937,
      "tlm": 5938,
      "tln": 5939,
      "tlo": 5940,
      "tlp": 5941,
      "tlq": 5942,
      "tlr": 5943,
      "tls": 5944,
      "tlt": 5945,
      "tlu": 5946,
      "tlv": 5947,
      "tlx": 5948,
      "tly": 5949,
      "tma": 5950,
      "tmb": 5951,
      "tmc": 5952,
      "tmd": 5953,
      "tmf": 5954,
      "tmg": 5955,
      "tmi": 5956,
      "tmj": 5957,
      "tml": 5958,
      "tmm": 5959,
      "tmn": 5960,
      "tmo": 5961,
      "tmq": 5962,
      "tmr": 5963,
      "tms": 5964,
      "tmt": 5965,
      "tmu": 5966,
      "tmv": 5967,
      "tmw": 5968,
      "tmy": 5969,
      "tmz": 5970,
      "tna": 5971,
      "tnb": 5972,
      "tnc": 5973,
      "tnd": 5974,
      "tng": 5975,
      "tnh": 5976,
      "tni": 5977,
      "tnk": 5978,
      "tnl": 5979,
      "tnm": 5980,
      "tnn": 5981,
      "tno": 5982,
      "tnp": 5983,
      "tnq": 5984,
      "tnr": 5985,
      "tns": 5986,
      "tnt": 5987,
      "tnu": 5988,
      "tnv": 5989,
      "tnw": 5990,
      "tnx": 5991,
      "tny": 5992,
      "tnz": 5993,
      "tob": 5994,
      "toc": 5995,
      "tod": 5996,
      "tof": 5997,
      "tog": 5998,
      "toh": 5999,
      "toi": 6000,
      "toj": 6001,
      "tol": 6002,
      "tom": 6003,
      "ton": 6004,
      "too": 6005,
      "top": 6006,
      "toq": 6007,
      "tor": 6008,
      "tos": 6009,
      "tou": 6010,
      "tov": 6011,
      "tow": 6012,
      "tox": 6013,
      "toy": 6014,
      "toz": 6015,
      "tpa": 6016,
      "tpc": 6017,
      "tpe": 6018,
      "tpf": 6019,
      "tpg": 6020,
      "tpi": 6021,
      "tpj": 6022,
      "tpk": 6023,
      "tpl": 6024,
      "tpm": 6025,
      "tpn": 6026,
      "tpo": 6027,
      "tpp": 6028,
      "tpq": 6029,
      "tpr": 6030,
      "tpt": 6031,
      "tpu": 6032,
      "tpv": 6033,
      "tpw": 6034,
      "tpx": 6035,
      "tpy": 6036,
      "tpz": 6037,
      "tqb": 6038,
      "tql": 6039,
      "tqm": 6040,
      "tqn": 6041,
      "tqo": 6042,
      "tqp": 6043,
      "tqq": 6044,
      "tqr": 6045,
      "tqt": 6046,
      "tqu": 6047,
      "tqw": 6048,
      "tra": 6049,
      "trb": 6050,
      "trc": 6051,
      "trd": 6052,
      "tre": 6053,
      "trf": 6054,
      "trg": 6055,
      "trh": 6056,
      "tri": 6057,
      "trj": 6058,
      "trm": 6059,
      "trn": 6060,
      "tro": 6061,
      "trp": 6062,
      "trq": 6063,
      "trr": 6064,
      "trs": 6065,
      "trt": 6066,
      "tru": 6067,
      "trv": 6068,
      "trw": 6069,
      "trx": 6070,
      "try": 6071,
      "trz": 6072,
      "tsa": 6073,
      "tsb": 6074,
      "tsc": 6075,
      "tsd": 6076,
      "tsg": 6077,
      "tsh": 6078,
      "tsi": 6079,
      "tsj": 6080,
      "tsk": 6081,
      "tsl": 6082,
      "tsn": 6083,
      "tso": 6084,
      "tsp": 6085,
      "tsr": 6086,
      "tst": 6087,
      "tsu": 6088,
      "tsv": 6089,
      "tsw": 6090,
      "tsx": 6091,
      "tsz": 6092,
      "tta": 6093,
      "ttb": 6094,
      "ttc": 6095,
      "ttd": 6096,
      "tte": 6097,
      "ttf": 6098,
      "ttg": 6099,
      "tth": 6100,
      "tti": 6101,
      "ttj": 6102,
      "ttk": 6103,
      "ttl": 6104,
      "ttm": 6105,
      "ttn": 6106,
      "tto": 6107,
      "ttp": 6108,
      "ttq": 6109,
      "ttr": 6110,
      "tts": 6111,
      "ttt": 6112,
      "ttu": 6113,
      "ttv": 6114,
      "ttw": 6115,
      "tty": 6116,
      "ttz": 6117,
      "tua": 6118,
      "tub": 6119,
      "tuc": 6120,
      "tud": 6121,
      "tue": 6122,
      "tuf": 6123,
      "tug": 6124,
      "tuh": 6125,
      "tui": 6126,
      "tuj": 6127,
      "tuk": 6128,
      "tul": 6129,
      "tum": 6130,
      "tun": 6131,
      "tuo": 6132,
      "tuq": 6133,
      "tur": 6134,
      "tus": 6135,
      "tuu": 6136,
      "tuv": 6137,
      "tux": 6138,
      "tuy": 6139,
      "tuz": 6140,
      "tva": 6141,
      "tvd": 6142,
      "tve": 6143,
      "tvk": 6144,
      "tvl": 6145,
      "tvm": 6146,
      "tvn": 6147,
      "tvo": 6148,
      "tvs": 6149,
      "tvt": 6150,
      "tvu": 6151,
      "tvw": 6152,
      "tvy": 6153,
      "twa": 6154,
      "twb": 6155,
      "twc": 6156,
      "twd": 6157,
      "twe": 6158,
      "twf": 6159,
      "twg": 6160,
      "twh": 6161,
      "twl": 6162,
      "twn": 6163,
      "two": 6164,
      "twp": 6165,
      "twq": 6166,
      "twr": 6167,
      "twt": 6168,
      "twu": 6169,
      "tww": 6170,
      "twx": 6171,
      "twy": 6172,
      "txa": 6173,
      "txb": 6174,
      "txc": 6175,
      "txe": 6176,
      "txg": 6177,
      "txh": 6178,
      "txi": 6179,
      "txj": 6180,
      "txm": 6181,
      "txn": 6182,
      "txo": 6183,
      "txq": 6184,
      "txs": 6185,
      "txt": 6186,
      "txu": 6187,
      "txx": 6188,
      "txy": 6189,
      "tya": 6190,
      "tye": 6191,
      "tyh": 6192,
      "tyi": 6193,
      "tyj": 6194,
      "tyn": 6195,
      "typ": 6196,
      "tyr": 6197,
      "tys": 6198,
      "tyt": 6199,
      "tyu": 6200,
      "tyv": 6201,
      "tyx": 6202,
      "tyz": 6203,
      "tzh": 6204,
      "tzj": 6205,
      "tzm": 6206,
      "tzn": 6207,
      "tzo": 6208,
      "tzx": 6209,
      "uan": 6210,
      "uar": 6211,
      "uba": 6212,
      "ubi": 6213,
      "ubl": 6214,
      "ubr": 6215,
      "ubu": 6216,
      "uby": 6217,
      "uda": 6218,
      "ude": 6219,
      "udg": 6220,
      "udi": 6221,
      "udj": 6222,
      "udl": 6223,
      "udm": 6224,
      "udu": 6225,
      "ues": 6226,
      "ufi": 6227,
      "uga": 6228,
      "ugb": 6229,
      "uge": 6230,
      "ugo": 6231,
      "uha": 6232,
      "uhn": 6233,
      "uig": 6234,
      "uis": 6235,
      "uiv": 6236,
      "uji": 6237,
      "uka": 6238,
      "ukg": 6239,
      "ukh": 6240,
      "ukp": 6241,
      "ukq": 6242,
      "ukr": 6243,
      "uku": 6244,
      "ukv": 6245,
      "ukw": 6246,
      "uky": 6247,
      "ula": 6248,
      "ulb": 6249,
      "ulc": 6250,
      "ule": 6251,
      "ulf": 6252,
      "uli": 6253,
      "ulk": 6254,
      "ull": 6255,
      "ulm": 6256,
      "uln": 6257,
      "ulu": 6258,
      "ulw": 6259,
      "uma": 6260,
      "umb": 6261,
      "umd": 6262,
      "umg": 6263,
      "umi": 6264,
      "umm": 6265,
      "umn": 6266,
      "umo": 6267,
      "ump": 6268,
      "umr": 6269,
      "ums": 6270,
      "umu": 6271,
      "una": 6272,
      "une": 6273,
      "ung": 6274,
      "uni": 6275,
      "unk": 6276,
      "unm": 6277,
      "unn": 6278,
      "unr": 6279,
      "unu": 6280,
      "unz": 6281,
      "upi": 6282,
      "upv": 6283,
      "ura": 6284,
      "urb": 6285,
      "urc": 6286,
      "urd": 6287,
      "ure": 6288,
      "urg": 6289,
      "urh": 6290,
      "uri": 6291,
      "urk": 6292,
      "url": 6293,
      "urm": 6294,
      "urn": 6295,
      "uro": 6296,
      "urr": 6297,
      "urt": 6298,
      "uru": 6299,
      "urv": 6300,
      "urw": 6301,
      "urx": 6302,
      "ury": 6303,
      "urz": 6304,
      "usa": 6305,
      "ush": 6306,
      "usi": 6307,
      "usk": 6308,
      "usp": 6309,
      "usu": 6310,
      "uta": 6311,
      "ute": 6312,
      "utp": 6313,
      "utr": 6314,
      "utu": 6315,
      "uum": 6316,
      "uur": 6317,
      "uuu": 6318,
      "uve": 6319,
      "uvh": 6320,
      "uvl": 6321,
      "uwa": 6322,
      "uya": 6323,
      "uzn": 6324,
      "uzs": 6325,
      "vaa": 6326,
      "vae": 6327,
      "vaf": 6328,
      "vag": 6329,
      "vah": 6330,
      "vai": 6331,
      "vaj": 6332,
      "val": 6333,
      "vam": 6334,
      "van": 6335,
      "vao": 6336,
      "vap": 6337,
      "var": 6338,
      "vas": 6339,
      "vau": 6340,
      "vav": 6341,
      "vay": 6342,
      "vbb": 6343,
      "vec": 6344,
      "ved": 6345,
      "vel": 6346,
      "vem": 6347,
      "ven": 6348,
      "veo": 6349,
      "vep": 6350,
      "ver": 6351,
      "vgr": 6352,
      "vgt": 6353,
      "vic": 6354,
      "vid": 6355,
      "vie": 6356,
      "vif": 6357,
      "vig": 6358,
      "vil": 6359,
      "vin": 6360,
      "vis": 6361,
      "vit": 6362,
      "viv": 6363,
      "vka": 6364,
      "vkj": 6365,
      "vkk": 6366,
      "vkl": 6367,
      "vkm": 6368,
      "vko": 6369,
      "vkp": 6370,
      "vkt": 6371,
      "vku": 6372,
      "vlp": 6373,
      "vls": 6374,
      "vma": 6375,
      "vmb": 6376,
      "vmc": 6377,
      "vmd": 6378,
      "vme": 6379,
      "vmf": 6380,
      "vmg": 6381,
      "vmh": 6382,
      "vmi": 6383,
      "vmj": 6384,
      "vmk": 6385,
      "vml": 6386,
      "vmm": 6387,
      "vmp": 6388,
      "vmq": 6389,
      "vmr": 6390,
      "vmu": 6391,
      "vmv": 6392,
      "vmw": 6393,
      "vmx": 6394,
      "vmy": 6395,
      "vmz": 6396,
      "vnk": 6397,
      "vnm": 6398,
      "vnp": 6399,
      "vor": 6400,
      "vot": 6401,
      "vra": 6402,
      "vro": 6403,
      "vrs": 6404,
      "vrt": 6405,
      "vto": 6406,
      "vum": 6407,
      "vun": 6408,
      "vut": 6409,
      "vwa": 6410,
      "waa": 6411,
      "wab": 6412,
      "wac": 6413,
      "wad": 6414,
      "wae": 6415,
      "wag": 6416,
      "wah": 6417,
      "waj": 6418,
      "wal": 6419,
      "wam": 6420,
      "wan": 6421,
      "wao": 6422,
      "wap": 6423,
      "waq": 6424,
      "war": 6425,
      "was": 6426,
      "wat": 6427,
      "wau": 6428,
      "wav": 6429,
      "waw": 6430,
      "wax": 6431,
      "way": 6432,
      "waz": 6433,
      "wba": 6434,
      "wbb": 6435,
      "wbe": 6436,
      "wbf": 6437,
      "wbh": 6438,
      "wbi": 6439,
      "wbj": 6440,
      "wbk": 6441,
      "wbl": 6442,
      "wbm": 6443,
      "wbp": 6444,
      "wbq": 6445,
      "wbr": 6446,
      "wbt": 6447,
      "wbv": 6448,
      "wbw": 6449,
      "wca": 6450,
      "wci": 6451,
      "wdd": 6452,
      "wdg": 6453,
      "wdj": 6454,
      "wdu": 6455,
      "wea": 6456,
      "wec": 6457,
      "wed": 6458,
      "weh": 6459,
      "wei": 6460,
      "wem": 6461,
      "weo": 6462,
      "wep": 6463,
      "wer": 6464,
      "wes": 6465,
      "wet": 6466,
      "wew": 6467,
      "wfg": 6468,
      "wga": 6469,
      "wgb": 6470,
      "wgg": 6471,
      "wgi": 6472,
      "wgo": 6473,
      "wgu": 6474,
      "wgy": 6475,
      "wha": 6476,
      "whg": 6477,
      "whk": 6478,
      "wib": 6479,
      "wic": 6480,
      "wie": 6481,
      "wig": 6482,
      "wih": 6483,
      "wii": 6484,
      "wij": 6485,
      "wik": 6486,
      "wil": 6487,
      "wim": 6488,
      "win": 6489,
      "wir": 6490,
      "wiu": 6491,
      "wiv": 6492,
      "wiy": 6493,
      "wja": 6494,
      "wji": 6495,
      "wka": 6496,
      "wkd": 6497,
      "wkl": 6498,
      "wku": 6499,
      "wkw": 6500,
      "wla": 6501,
      "wlc": 6502,
      "wle": 6503,
      "wlg": 6504,
      "wlh": 6505,
      "wli": 6506,
      "wlk": 6507,
      "wll": 6508,
      "wln": 6509,
      "wlo": 6510,
      "wlr": 6511,
      "wls": 6512,
      "wlu": 6513,
      "wlv": 6514,
      "wlw": 6515,
      "wlx": 6516,
      "wly": 6517,
      "wmb": 6518,
      "wmc": 6519,
      "wmd": 6520,
      "wme": 6521,
      "wmg": 6522,
      "wmh": 6523,
      "wmi": 6524,
      "wmm": 6525,
      "wmn": 6526,
      "wmo": 6527,
      "wms": 6528,
      "wmt": 6529,
      "wmw": 6530,
      "wmx": 6531,
      "wnb": 6532,
      "wnc": 6533,
      "wnd": 6534,
      "wne": 6535,
      "wng": 6536,
      "wni": 6537,
      "wnk": 6538,
      "wnm": 6539,
      "wno": 6540,
      "wnp": 6541,
      "wnu": 6542,
      "wnw": 6543,
      "wny": 6544,
      "woa": 6545,
      "wob": 6546,
      "woc": 6547,
      "wod": 6548,
      "woe": 6549,
      "wof": 6550,
      "wog": 6551,
      "woi": 6552,
      "wok": 6553,
      "wol": 6554,
      "wom": 6555,
      "won": 6556,
      "woo": 6557,
      "wor": 6558,
      "wos": 6559,
      "wow": 6560,
      "wpc": 6561,
      "wrb": 6562,
      "wrg": 6563,
      "wrh": 6564,
      "wri": 6565,
      "wrk": 6566,
      "wrl": 6567,
      "wrm": 6568,
      "wrn": 6569,
      "wro": 6570,
      "wrp": 6571,
      "wrr": 6572,
      "wrs": 6573,
      "wru": 6574,
      "wrv": 6575,
      "wrw": 6576,
      "wrx": 6577,
      "wry": 6578,
      "wrz": 6579,
      "wsa": 6580,
      "wsi": 6581,
      "wsk": 6582,
      "wsr": 6583,
      "wss": 6584,
      "wsv": 6585,
      "wtf": 6586,
      "wth": 6587,
      "wti": 6588,
      "wtk": 6589,
      "wtm": 6590,
      "wtw": 6591,
      "wua": 6592,
      "wub": 6593,
      "wud": 6594,
      "wuh": 6595,
      "wul": 6596,
      "wum": 6597,
      "wun": 6598,
      "wur": 6599,
      "wut": 6600,
      "wuu": 6601,
      "wuv": 6602,
      "wux": 6603,
      "wuy": 6604,
      "wwa": 6605,
      "wwo": 6606,
      "wwr": 6607,
      "www": 6608,
      "wxa": 6609,
      "wxw": 6610,
      "wya": 6611,
      "wyb": 6612,
      "wyi": 6613,
      "wym": 6614,
      "wyr": 6615,
      "wyy": 6616,
      "xaa": 6617,
      "xab": 6618,
      "xac": 6619,
      "xad": 6620,
      "xag": 6621,
      "xak": 6622,
      "xal": 6623,
      "xam": 6624,
      "xan": 6625,
      "xap": 6626,
      "xar": 6627,
      "xas": 6628,
      "xat": 6629,
      "xau": 6630,
      "xav": 6631,
      "xaw": 6632,
      "xay": 6633,
      "xbc": 6634,
      "xbe": 6635,
      "xbg": 6636,
      "xbi": 6637,
      "xbn": 6638,
      "xbo": 6639,
      "xbp": 6640,
      "xbr": 6641,
      "xby": 6642,
      "xce": 6643,
      "xcg": 6644,
      "xch": 6645,
      "xcl": 6646,
      "xcm": 6647,
      "xcn": 6648,
      "xco": 6649,
      "xcr": 6650,
      "xct": 6651,
      "xcv": 6652,
      "xcw": 6653,
      "xcy": 6654,
      "xda": 6655,
      "xdc": 6656,
      "xdk": 6657,
      "xdo": 6658,
      "xdy": 6659,
      "xeb": 6660,
      "xed": 6661,
      "xeg": 6662,
      "xel": 6663,
      "xem": 6664,
      "xer": 6665,
      "xes": 6666,
      "xet": 6667,
      "xeu": 6668,
      "xfa": 6669,
      "xga": 6670,
      "xgb": 6671,
      "xgd": 6672,
      "xgf": 6673,
      "xgg": 6674,
      "xgm": 6675,
      "xgu": 6676,
      "xgw": 6677,
      "xhd": 6678,
      "xhe": 6679,
      "xho": 6680,
      "xht": 6681,
      "xhu": 6682,
      "xib": 6683,
      "xii": 6684,
      "xir": 6685,
      "xiy": 6686,
      "xjb": 6687,
      "xka": 6688,
      "xkb": 6689,
      "xkc": 6690,
      "xkd": 6691,
      "xke": 6692,
      "xkf": 6693,
      "xkg": 6694,
      "xkj": 6695,
      "xkk": 6696,
      "xkl": 6697,
      "xkn": 6698,
      "xkp": 6699,
      "xkq": 6700,
      "xkr": 6701,
      "xks": 6702,
      "xkt": 6703,
      "xku": 6704,
      "xkv": 6705,
      "xkw": 6706,
      "xkx": 6707,
      "xky": 6708,
      "xkz": 6709,
      "xla": 6710,
      "xlc": 6711,
      "xld": 6712,
      "xlo": 6713,
      "xlp": 6714,
      "xls": 6715,
      "xlu": 6716,
      "xma": 6717,
      "xmb": 6718,
      "xmc": 6719,
      "xmd": 6720,
      "xmf": 6721,
      "xmg": 6722,
      "xmh": 6723,
      "xmj": 6724,
      "xmm": 6725,
      "xmp": 6726,
      "xmr": 6727,
      "xmt": 6728,
      "xmu": 6729,
      "xmv": 6730,
      "xmw": 6731,
      "xmx": 6732,
      "xmy": 6733,
      "xmz": 6734,
      "xna": 6735,
      "xnb": 6736,
      "xng": 6737,
      "xni": 6738,
      "xnj": 6739,
      "xnm": 6740,
      "xnn": 6741,
      "xnq": 6742,
      "xnr": 6743,
      "xns": 6744,
      "xny": 6745,
      "xnz": 6746,
      "xoc": 6747,
      "xod": 6748,
      "xog": 6749,
      "xoi": 6750,
      "xok": 6751,
      "xom": 6752,
      "xon": 6753,
      "xoo": 6754,
      "xop": 6755,
      "xor": 6756,
      "xow": 6757,
      "xpa": 6758,
      "xpc": 6759,
      "xpe": 6760,
      "xpg": 6761,
      "xpk": 6762,
      "xpm": 6763,
      "xpo": 6764,
      "xpq": 6765,
      "xpr": 6766,
      "xps": 6767,
      "xpt": 6768,
      "xpu": 6769,
      "xqt": 6770,
      "xra": 6771,
      "xrb": 6772,
      "xrd": 6773,
      "xre": 6774,
      "xri": 6775,
      "xrn": 6776,
      "xru": 6777,
      "xrw": 6778,
      "xsa": 6779,
      "xsb": 6780,
      "xsd": 6781,
      "xse": 6782,
      "xsh": 6783,
      "xsi": 6784,
      "xsl": 6785,
      "xsm": 6786,
      "xsn": 6787,
      "xsp": 6788,
      "xsq": 6789,
      "xsr": 6790,
      "xsu": 6791,
      "xsy": 6792,
      "xta": 6793,
      "xtb": 6794,
      "xtc": 6795,
      "xtd": 6796,
      "xte": 6797,
      "xtg": 6798,
      "xth": 6799,
      "xti": 6800,
      "xtj": 6801,
      "xtl": 6802,
      "xtm": 6803,
      "xtn": 6804,
      "xto": 6805,
      "xtp": 6806,
      "xtq": 6807,
      "xts": 6808,
      "xtt": 6809,
      "xtu": 6810,
      "xtv": 6811,
      "xtw": 6812,
      "xty": 6813,
      "xua": 6814,
      "xub": 6815,
      "xud": 6816,
      "xug": 6817,
      "xuj": 6818,
      "xul": 6819,
      "xum": 6820,
      "xun": 6821,
      "xuo": 6822,
      "xup": 6823,
      "xur": 6824,
      "xut": 6825,
      "xuu": 6826,
      "xve": 6827,
      "xvi": 6828,
      "xwa": 6829,
      "xwc": 6830,
      "xwe": 6831,
      "xwg": 6832,
      "xwk": 6833,
      "xwl": 6834,
      "xwr": 6835,
      "xwt": 6836,
      "xww": 6837,
      "xxb": 6838,
      "xxk": 6839,
      "xxm": 6840,
      "xxr": 6841,
      "xxt": 6842,
      "xya": 6843,
      "xyb": 6844,
      "xyj": 6845,
      "xyk": 6846,
      "xyt": 6847,
      "xyy": 6848,
      "xzh": 6849,
      "yaa": 6850,
      "yab": 6851,
      "yac": 6852,
      "yad": 6853,
      "yae": 6854,
      "yaf": 6855,
      "yag": 6856,
      "yah": 6857,
      "yai": 6858,
      "yaj": 6859,
      "yak": 6860,
      "yal": 6861,
      "yam": 6862,
      "yan": 6863,
      "yao": 6864,
      "yap": 6865,
      "yaq": 6866,
      "yar": 6867,
      "yas": 6868,
      "yat": 6869,
      "yau": 6870,
      "yav": 6871,
      "yaw": 6872,
      "yay": 6873,
      "yaz": 6874,
      "yba": 6875,
      "ybb": 6876,
      "ybe": 6877,
      "ybh": 6878,
      "ybi": 6879,
      "ybj": 6880,
      "ybk": 6881,
      "ybl": 6882,
      "ybm": 6883,
      "ybn": 6884,
      "ybo": 6885,
      "ybx": 6886,
      "yby": 6887,
      "ych": 6888,
      "ycl": 6889,
      "ycn": 6890,
      "ycp": 6891,
      "yda": 6892,
      "ydd": 6893,
      "yde": 6894,
      "ydg": 6895,
      "ydk": 6896,
      "yea": 6897,
      "yee": 6898,
      "yei": 6899,
      "yej": 6900,
      "yel": 6901,
      "yer": 6902,
      "yes": 6903,
      "yet": 6904,
      "yeu": 6905,
      "yev": 6906,
      "yey": 6907,
      "yga": 6908,
      "ygl": 6909,
      "ygm": 6910,
      "ygp": 6911,
      "ygr": 6912,
      "ygw": 6913,
      "yha": 6914,
      "yhd": 6915,
      "yhl": 6916,
      "yia": 6917,
      "yif": 6918,
      "yig": 6919,
      "yih": 6920,
      "yii": 6921,
      "yij": 6922,
      "yik": 6923,
      "yil": 6924,
      "yim": 6925,
      "yin": 6926,
      "yip": 6927,
      "yiq": 6928,
      "yir": 6929,
      "yis": 6930,
      "yit": 6931,
      "yiu": 6932,
      "yiv": 6933,
      "yix": 6934,
      "yiz": 6935,
      "yka": 6936,
      "ykg": 6937,
      "yki": 6938,
      "ykk": 6939,
      "ykl": 6940,
      "ykm": 6941,
      "ykn": 6942,
      "yko": 6943,
      "ykr": 6944,
      "ykt": 6945,
      "yku": 6946,
      "yky": 6947,
      "yla": 6948,
      "yle": 6949,
      "ylg": 6950,
      "yli": 6951,
      "yll": 6952,
      "ylm": 6953,
      "yln": 6954,
      "ylo": 6955,
      "ylr": 6956,
      "ylu": 6957,
      "yly": 6958,
      "ymb": 6959,
      "ymc": 6960,
      "ymd": 6961,
      "yme": 6962,
      "ymh": 6963,
      "ymi": 6964,
      "ymk": 6965,
      "yml": 6966,
      "ymm": 6967,
      "ymn": 6968,
      "ymo": 6969,
      "ymp": 6970,
      "ymq": 6971,
      "ymr": 6972,
      "ymx": 6973,
      "ymz": 6974,
      "yna": 6975,
      "ynd": 6976,
      "yng": 6977,
      "ynk": 6978,
      "ynl": 6979,
      "ynn": 6980,
      "yno": 6981,
      "ynq": 6982,
      "yns": 6983,
      "ynu": 6984,
      "yob": 6985,
      "yog": 6986,
      "yoi": 6987,
      "yok": 6988,
      "yom": 6989,
      "yon": 6990,
      "yor": 6991,
      "yot": 6992,
      "yox": 6993,
      "yoy": 6994,
      "ypa": 6995,
      "ypb": 6996,
      "ypg": 6997,
      "yph": 6998,
      "ypm": 6999,
      "ypn": 7000,
      "ypo": 7001,
      "ypp": 7002,
      "ypz": 7003,
      "yra": 7004,
      "yrb": 7005,
      "yre": 7006,
      "yrk": 7007,
      "yrl": 7008,
      "yrn": 7009,
      "yro": 7010,
      "yrw": 7011,
      "yry": 7012,
      "ysd": 7013,
      "ysg": 7014,
      "ysn": 7015,
      "yso": 7016,
      "ysr": 7017,
      "yss": 7018,
      "ysy": 7019,
      "yta": 7020,
      "ytl": 7021,
      "ytp": 7022,
      "ytw": 7023,
      "yua": 7024,
      "yub": 7025,
      "yuc": 7026,
      "yud": 7027,
      "yue": 7028,
      "yuf": 7029,
      "yug": 7030,
      "yui": 7031,
      "yuj": 7032,
      "yuk": 7033,
      "yul": 7034,
      "yum": 7035,
      "yun": 7036,
      "yup": 7037,
      "yuq": 7038,
      "yur": 7039,
      "yut": 7040,
      "yuw": 7041,
      "yux": 7042,
      "yuy": 7043,
      "yuz": 7044,
      "yva": 7045,
      "yvt": 7046,
      "ywa": 7047,
      "ywg": 7048,
      "ywl": 7049,
      "ywn": 7050,
      "ywq": 7051,
      "ywr": 7052,
      "ywt": 7053,
      "ywu": 7054,
      "yww": 7055,
      "yxg": 7056,
      "yxl": 7057,
      "yxm": 7058,
      "yxy": 7059,
      "yyr": 7060,
      "yyu": 7061,
      "yyz": 7062,
      "yzg": 7063,
      "yzk": 7064,
      "zaa": 7065,
      "zab": 7066,
      "zac": 7067,
      "zad": 7068,
      "zae": 7069,
      "zaf": 7070,
      "zag": 7071,
      "zah": 7072,
      "zai": 7073,
      "zaj": 7074,
      "zak": 7075,
      "zal": 7076,
      "zam": 7077,
      "zao": 7078,
      "zaq": 7079,
      "zar": 7080,
      "zas": 7081,
      "zat": 7082,
      "zau": 7083,
      "zav": 7084,
      "zaw": 7085,
      "zax": 7086,
      "zay": 7087,
      "zaz": 7088,
      "zbc": 7089,
      "zbe": 7090,
      "zbt": 7091,
      "zbu": 7092,
      "zbw": 7093,
      "zca": 7094,
      "zch": 7095,
      "zdj": 7096,
      "zea": 7097,
      "zeg": 7098,
      "zeh": 7099,
      "zen": 7100,
      "zga": 7101,
      "zgb": 7102,
      "zgm": 7103,
      "zgn": 7104,
      "zgr": 7105,
      "zhb": 7106,
      "zhd": 7107,
      "zhi": 7108,
      "zhn": 7109,
      "zhw": 7110,
      "zia": 7111,
      "zik": 7112,
      "zil": 7113,
      "zim": 7114,
      "zin": 7115,
      "ziw": 7116,
      "ziz": 7117,
      "zka": 7118,
      "zkk": 7119,
      "zko": 7120,
      "zkp": 7121,
      "zkr": 7122,
      "zkt": 7123,
      "zku": 7124,
      "zla": 7125,
      "zlj": 7126,
      "zlm": 7127,
      "zln": 7128,
      "zlq": 7129,
      "zma": 7130,
      "zmb": 7131,
      "zmc": 7132,
      "zmd": 7133,
      "zme": 7134,
      "zmf": 7135,
      "zmg": 7136,
      "zmh": 7137,
      "zmi": 7138,
      "zmj": 7139,
      "zmk": 7140,
      "zml": 7141,
      "zmm": 7142,
      "zmn": 7143,
      "zmo": 7144,
      "zmp": 7145,
      "zmq": 7146,
      "zmr": 7147,
      "zms": 7148,
      "zmt": 7149,
      "zmu": 7150,
      "zmv": 7151,
      "zmw": 7152,
      "zmx": 7153,
      "zmy": 7154,
      "zmz": 7155,
      "zna": 7156,
      "zne": 7157,
      "zng": 7158,
      "zns": 7159,
      "zoc": 7160,
      "zoh": 7161,
      "zom": 7162,
      "zoo": 7163,
      "zoq": 7164,
      "zor": 7165,
      "zos": 7166,
      "zpa": 7167,
      "zpb": 7168,
      "zpc": 7169,
      "zpd": 7170,
      "zpe": 7171,
      "zpf": 7172,
      "zpg": 7173,
      "zph": 7174,
      "zpi": 7175,
      "zpj": 7176,
      "zpk": 7177,
      "zpl": 7178,
      "zpm": 7179,
      "zpn": 7180,
      "zpo": 7181,
      "zpp": 7182,
      "zpq": 7183,
      "zpr": 7184,
      "zps": 7185,
      "zpt": 7186,
      "zpu": 7187,
      "zpv": 7188,
      "zpw": 7189,
      "zpx": 7190,
      "zpy": 7191,
      "zpz": 7192,
      "zqe": 7193,
      "zrn": 7194,
      "zro": 7195,
      "zrs": 7196,
      "zsa": 7197,
      "zsm": 7198,
      "zsr": 7199,
      "zsu": 7200,
      "zte": 7201,
      "ztg": 7202,
      "ztl": 7203,
      "ztm": 7204,
      "ztn": 7205,
      "ztp": 7206,
      "ztq": 7207,
      "zts": 7208,
      "ztt": 7209,
      "ztu": 7210,
      "ztx": 7211,
      "zty": 7212,
      "zua": 7213,
      "zuh": 7214,
      "zul": 7215,
      "zum": 7216,
      "zun": 7217,
      "zuy": 7218,
      "zwa": 7219,
      "zyb": 7220,
      "zyg": 7221,
      "zyj": 7222,
      "zyn": 7223,
      "zyp": 7224,
      "zzj": 7225,
      "en-us": 7226,
      "en-sc": 7227,
      "fr-be": 7228,
      "fr-sw": 7229,
      "pt-br": 7230,
      "spa-lat": 7231,
      "vi-ctr": 7232,
      "vi-so": 7233
    }

def generate_feature_lookup():
    return {
        '~': {'symbol_type': 'silence'},
        '#': {'symbol_type': 'end of sentence'},
        '?': {'symbol_type': 'questionmark'},
        '!': {'symbol_type': 'exclamationmark'},
        '.': {'symbol_type': 'fullstop'},
        ' ': {'symbol_type': 'word-boundary'},
        'ɜ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'open-mid',
            'vowel_roundedness': 'unrounded',
        },
        'ə': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'mid',
            'vowel_roundedness': 'unrounded',
        },
        'a': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'open',
            'vowel_roundedness': 'unrounded',
        },
        'ð': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'dental',
            'consonant_manner': 'fricative'
        },
        'ɛ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'open-mid',
            'vowel_roundedness': 'unrounded',
        },
        'ɪ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front_central',
            'vowel_openness'   : 'close_close-mid',
            'vowel_roundedness': 'unrounded',
        },
        'ŋ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'nasal'
        },
        'ɔ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'open-mid',
            'vowel_roundedness': 'rounded',
        },
        'ɒ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'open',
            'vowel_roundedness': 'rounded',
        },
        'ɾ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'flap'
        },
        'ʃ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'postalveolar',
            'consonant_manner': 'fricative'
        },
        'θ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'dental',
            'consonant_manner': 'fricative'
        },
        'ʊ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central_back',
            'vowel_openness'   : 'close_close-mid',
            'vowel_roundedness': 'unrounded'
        },
        'ʌ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'open-mid',
            'vowel_roundedness': 'unrounded'
        },
        'ʒ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'postalveolar',
            'consonant_manner': 'fricative'
        },
        'æ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'open-mid_open',
            'vowel_roundedness': 'unrounded'
        },
        'b': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'plosive'
        },
        'ʔ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'glottal',
            'consonant_manner': 'plosive'
        },
        'd': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'plosive'
        },
        'e': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'unrounded'
        },
        'f': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'labiodental',
            'consonant_manner': 'fricative'
        },
        'ɡ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'plosive'
        },
        'h': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'glottal',
            'consonant_manner': 'fricative'
        },
        'i': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'unrounded'
        },
        'j': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'approximant'
        },
        'k': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'plosive'
        },
        'l': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'lateral-approximant'
        },
        'm': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'nasal'
        },
        'n': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'nasal'
        },
        'ɳ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'nasal'
        },
        'o': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'rounded'
        },
        'p': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'plosive'
        },
        'ɹ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'approximant'
        },
        'r': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'trill'
        },
        's': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'fricative'
        },
        't': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'plosive'
        },
        'u': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'rounded',
        },
        'v': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'labiodental',
            'consonant_manner': 'fricative'
        },
        'w': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'labial-velar',
            'consonant_manner': 'approximant'
        },
        'x': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'fricative'
        },
        'z': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'fricative'
        },
        'ʀ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'trill'
        },
        'ø': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'rounded'
        },
        'ç': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'fricative'
        },
        'ɐ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'open',
            'vowel_roundedness': 'unrounded'
        },
        'œ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'open-mid',
            'vowel_roundedness': 'rounded'
        },
        'y': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'rounded'
        },
        'ʏ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front_central',
            'vowel_openness'   : 'close_close-mid',
            'vowel_roundedness': 'rounded'
        },
        'ɑ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'open',
            'vowel_roundedness': 'unrounded'
        },
        'c': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'plosive'
        },
        'ɲ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'nasal'
        },
        'ɣ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'fricative'
        },
        'ʎ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'lateral-approximant'
        },
        'β': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'fricative'
        },
        'ʝ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'fricative'
        },
        'ɟ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'plosive'
        },
        'q': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'plosive'
        },
        'ɕ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'alveolopalatal',
            'consonant_manner': 'fricative'
        },
        'ɭ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'lateral-approximant'
        },
        'ɵ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'rounded'
        },
        'ʑ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'alveolopalatal',
            'consonant_manner': 'fricative'
        },
        'ʋ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'labiodental',
            'consonant_manner': 'approximant'
        },
        'ʁ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'fricative'
        },
        'ɨ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'unrounded'
        },
        'ʂ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'fricative'
        },
        'ɓ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'implosive'
        },
        'ʙ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'vibrant'
        },
        'ɗ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'dental',
            'consonant_manner': 'implosive'
        },
        'ɖ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'plosive'
        },
        'χ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'fricative'
        },
        'ʛ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'implosive'
        },
        'ʟ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'lateral-approximant'
        },
        'ɽ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'flap'
        },
        'ɢ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'plosive'
        },
        'ɠ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'implosive'
        },
        'ǂ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'alveolopalatal',
            'consonant_manner': 'click'
        },
        'ɦ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'glottal',
            'consonant_manner': 'fricative'
        },
        'ǁ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'alveolar',
            'consonant_manner': 'click'
        },
        'ĩ': {  # identical description with i except nasal
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'unrounded',
            'consonant_manner' : 'nasal'
        },
        'ʍ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'labial-velar',
            'consonant_manner': 'fricative'
        },
        'ʕ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'pharyngal',
            'consonant_manner': 'fricative'
        },
        'ɻ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'approximant'
        },
        'ʄ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'palatal',
            'consonant_manner': 'implosive'
        },
        'ũ': {  # identical with u, but nasal
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'rounded',
            'consonant_manner' : 'nasal'
        },
        'ɤ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'unrounded',
        },
        'ɶ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'front',
            'vowel_openness'   : 'open',
            'vowel_roundedness': 'rounded',
        },
        'õ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'rounded',
            'consonant_manner' : 'nasal'
        },
        'ʡ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'epiglottal',
            'consonant_manner': 'plosive'
        },
        'ʈ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'plosive'
        },
        'ʜ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'epiglottal',
            'consonant_manner': 'fricative'
        },
        'ɱ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'labiodental',
            'consonant_manner': 'nasal'
        },
        'ɯ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'back',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'unrounded'
        },
        'ǀ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'dental',
            'consonant_manner': 'click'
        },
        'ɸ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'fricative'
        },
        'ʘ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'bilabial',
            'consonant_manner': 'click'
        },
        'ʐ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'retroflex',
            'consonant_manner': 'fricative'
        },
        'ɰ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'velar',
            'consonant_manner': 'approximant'
        },
        'ɘ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'close-mid',
            'vowel_roundedness': 'unrounded'
        },
        'ħ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'pharyngal',
            'consonant_manner': 'fricative'
        },
        'ɞ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'open-mid',
            'vowel_roundedness': 'rounded'
        },
        'ʉ': {
            'symbol_type'      : 'phoneme',
            'vowel_consonant'  : 'vowel',
            'VUV'              : 'voiced',
            'vowel_frontness'  : 'central',
            'vowel_openness'   : 'close',
            'vowel_roundedness': 'rounded'
        },
        'ɴ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'uvular',
            'consonant_manner': 'nasal'
        },
        'ʢ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'epiglottal',
            'consonant_manner': 'fricative'
        },
        'ѵ': {
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'voiced',
            'consonant_place' : 'labiodental',
            'consonant_manner': 'flap'
        },
        'ǃ': {  # looks deceivingly like an exclamation mark, but it's a different unicode entry
            'symbol_type'     : 'phoneme',
            'vowel_consonant' : 'consonant',
            'VUV'             : 'unvoiced',
            'consonant_place' : 'postalveolar',
            'consonant_manner': 'click'
        },

    }  # REMEMBER to also add the phonemes added here to the ID lookup below as the new highest ID

def get_phone_to_id():
    """
    for the states of the ctc loss and dijkstra/mas in the aligner
    cannot be extracted trivially from above because sets are unordered and the IDs need to be consistent
    """
    phone_to_id = dict()
    for index, phone in enumerate("~#?!ǃ.ɜəaðɛɪŋɔɒɾʃθʊʌʒæbʔdefghijklmnɳopɡɹrstuvwxzʀøçɐœyʏɑcɲɣʎβʝɟqɕɭɵʑʋʁɨʂɓʙɗɖχʛʟɽɢɠǂɦǁĩʍʕɻʄũɤɶõʡʈʜɱɯǀɸʘʐɰɘħɞʉɴʢѵ"):
        phone_to_id[phone] = index
    # the following lines fix an issue with the aligner: While the different punctuation marks have
    # different effects on their context, their realization in the signal is typically just silence.
    # Since this is common for all of them, the CTC objective malfunctions for our purposes of
    # alignment search. So it turned out that it's better to map all punctuation marks to silence.
    phone_to_id["#"] = phone_to_id["~"]
    phone_to_id["?"] = phone_to_id["~"]
    phone_to_id["!"] = phone_to_id["~"]
    phone_to_id["."] = phone_to_id["~"]
    return phone_to_id

def get_feature_to_index_lookup():
    return {
        # MODIFIER
        # -- stress: modified by the previous symbol
        "stressed"           : 0,
        # -- tone: modified by the following symbol
        "very-high-tone"     : 1,
        "high-tone"          : 2,
        "mid-tone"           : 3,
        "low-tone"           : 4,
        "very-low-tone"      : 5,
        "rising-tone"        : 6,
        "falling-tone"       : 7,
        "peaking-tone"       : 8,
        "dipping-tone"       : 9,
        # -- lengthening: modified by the following symbol
        "lengthened"         : 10,
        "half-length"        : 11,
        "shortened"          : 12,

        # CATEGORIES
        "consonant"          : 13,
        "vowel"              : 14,
        "phoneme"            : 15,

        # NON-SPEECH-MARKERS
        "silence"            : 16,
        "end of sentence"    : 17,
        "questionmark"       : 18,
        "exclamationmark"    : 19,
        "fullstop"           : 20,
        "word-boundary"      : 21,

        # PLACE
        "dental"             : 22,
        "postalveolar"       : 23,
        "velar"              : 24,
        "palatal"            : 25,
        "glottal"            : 26,
        "uvular"             : 27,
        "labiodental"        : 28,
        "labial-velar"       : 29,
        "alveolar"           : 30,
        "bilabial"           : 31,
        "alveolopalatal"     : 32,
        "retroflex"          : 33,
        "pharyngal"          : 34,
        "epiglottal"         : 35,

        # TONGUE POSITION
        "central"            : 36,
        "back"               : 37,
        "front_central"      : 38,
        "front"              : 39,
        "central_back"       : 40,

        # MOUTH OPENNESS
        "mid"                : 41,
        "close-mid"          : 42,
        "close"              : 43,
        "open-mid"           : 44,
        "close_close-mid"    : 45,
        "open-mid_open"      : 46,
        "open"               : 47,

        # MOUTH SHAPE
        "rounded"            : 48,
        "unrounded"          : 49,

        # MANNER
        "plosive"            : 50,
        "nasal"              : 51,
        "approximant"        : 52,
        "trill"              : 53,
        "flap"               : 54,
        "fricative"          : 55,
        "lateral-approximant": 56,
        "implosive"          : 57,
        "vibrant"            : 58,
        "click"              : 59,
        "ejective"           : 60,

        # TYPE
        "aspirated"          : 61,
        "unvoiced"           : 62,
        "voiced"             : 63,
    }

def generate_feature_table():
    ipa_to_phonemefeats = generate_feature_lookup()

    feat_types = set()
    for ipa in ipa_to_phonemefeats:
        if len(ipa) == 1:
            [feat_types.add(feat) for feat in ipa_to_phonemefeats[ipa].keys()]

    feat_to_val_set = dict()
    for feat in feat_types:
        feat_to_val_set[feat] = set()
    for ipa in ipa_to_phonemefeats:
        if len(ipa) == 1:
            for feat in ipa_to_phonemefeats[ipa]:
                feat_to_val_set[feat].add(ipa_to_phonemefeats[ipa][feat])

    value_list = set()
    for val_set in [feat_to_val_set[feat] for feat in feat_to_val_set]:
        for value in val_set:
            value_list.add(value)

    value_to_index = get_feature_to_index_lookup()

    phone_to_vector = dict()
    for ipa in ipa_to_phonemefeats:
        if len(ipa) == 1:
            phone_to_vector[ipa] = [0] * (15 + sum([len(values) for values in [feat_to_val_set[feat] for feat in feat_to_val_set]]))
            # 15 features come from modifiers, not from lexical sounds, so we have to add them to the ones we encounter naturally in the lexical sounds
            for feat in ipa_to_phonemefeats[ipa]:
                if ipa_to_phonemefeats[ipa][feat] in value_to_index:
                    phone_to_vector[ipa][value_to_index[ipa_to_phonemefeats[ipa][feat]]] = 1
            if phone_to_vector[ipa][value_to_index["phoneme"]] != 1:
                # it's not a phoneme, so we give it the silence marker, regardless of what it is.
                phone_to_vector[ipa][value_to_index["silence"]] = 1

    for feat in feat_to_val_set:
        for value in feat_to_val_set[feat]:
            if value not in value_to_index:
                print(f"Unknown feature value in featureset! {value}")
    return phone_to_vector

def english_text_expansion(text):
    """
    Apply as small part of the tacotron style text cleaning pipeline, suitable for e.g. LJSpeech.
    See https://github.com/keithito/tacotron/
    Careful: Only apply to english datasets. Different languages need different cleaners.
    """
    _abbreviations = [(re.compile('\\b%s\\.' % x[0], re.IGNORECASE), x[1]) for x in
                      [('Mrs.', 'misess'), ('Mr.', 'mister'), ('Dr.', 'doctor'), ('St.', 'saint'), ('Co.', 'company'), ('Jr.', 'junior'), ('Maj.', 'major'),
                       ('Gen.', 'general'), ('Drs.', 'doctors'), ('Rev.', 'reverend'), ('Lt.', 'lieutenant'), ('Hon.', 'honorable'), ('Sgt.', 'sergeant'),
                       ('Capt.', 'captain'), ('Esq.', 'esquire'), ('Ltd.', 'limited'), ('Col.', 'colonel'), ('Ft.', 'fort')]]
    for regex, replacement in _abbreviations:
        text = re.sub(regex, replacement, text)
    return text

def remove_french_spacing(text):
    text = text.replace(" »", '"').replace("« ", '"')
    for punc in ["!", ";", ":", ".", ",", "?", "-"]:
        text = text.replace(f" {punc}", punc)
    return text

def convert_kanji_to_pinyin_mandarin(text):
    return " ".join([x[0] for x in pinyin(text)])

def make_pad_mask(lengths, xs=None, length_dim=-1, device=None):
    """
    Make mask tensor containing indices of padded part.

    Args:
        lengths (LongTensor or List): Batch of lengths (B,).
        xs (Tensor, optional): The reference tensor.
            If set, masks will be the same shape as this tensor.
        length_dim (int, optional): Dimension indicator of the above tensor.
            See the example.

    Returns:
        Tensor: Mask tensor containing indices of padded part.
                dtype=torch.uint8 in PyTorch 1.2-
                dtype=torch.bool in PyTorch 1.2+ (including 1.2)

    """
    if length_dim == 0:
        raise ValueError("length_dim cannot be 0: {}".format(length_dim))

    if not isinstance(lengths, list):
        lengths = lengths.tolist()
    bs = int(len(lengths))
    if xs is None:
        maxlen = int(max(lengths))
    else:
        maxlen = xs.size(length_dim)

    if device is not None:
        seq_range = torch.arange(0, maxlen, dtype=torch.int64, device=device)
    else:
        seq_range = torch.arange(0, maxlen, dtype=torch.int64)
    seq_range_expand = seq_range.unsqueeze(0).expand(bs, maxlen)
    seq_length_expand = seq_range_expand.new(lengths).unsqueeze(-1)
    mask = seq_range_expand >= seq_length_expand

    if xs is not None:
        assert xs.size(0) == bs, (xs.size(0), bs)

        if length_dim < 0:
            length_dim = xs.dim() + length_dim
        # ind = (:, None, ..., None, :, , None, ..., None)
        ind = tuple(slice(None) if i in (0, length_dim) else None for i in range(xs.dim()))
        mask = mask[ind].expand_as(xs).to(xs.device)
    return mask

def make_non_pad_mask(lengths, xs=None, length_dim=-1, device=None):
    """
    Make mask tensor containing indices of non-padded part.

    Args:
        lengths (LongTensor or List): Batch of lengths (B,).
        xs (Tensor, optional): The reference tensor.
            If set, masks will be the same shape as this tensor.
        length_dim (int, optional): Dimension indicator of the above tensor.
            See the example.

    Returns:
        ByteTensor: mask tensor containing indices of padded part.
                    dtype=torch.uint8 in PyTorch 1.2-
                    dtype=torch.bool in PyTorch 1.2+ (including 1.2)

    """
    return ~make_pad_mask(lengths, xs, length_dim, device=device)

def get_feature_to_index_lookup():
    return {
        # MODIFIER
        # -- stress: modified by the previous symbol
        "stressed"           : 0,
        # -- tone: modified by the following symbol
        "very-high-tone"     : 1,
        "high-tone"          : 2,
        "mid-tone"           : 3,
        "low-tone"           : 4,
        "very-low-tone"      : 5,
        "rising-tone"        : 6,
        "falling-tone"       : 7,
        "peaking-tone"       : 8,
        "dipping-tone"       : 9,
        # -- lengthening: modified by the following symbol
        "lengthened"         : 10,
        "half-length"        : 11,
        "shortened"          : 12,

        # CATEGORIES
        "consonant"          : 13,
        "vowel"              : 14,
        "phoneme"            : 15,

        # NON-SPEECH-MARKERS
        "silence"            : 16,
        "end of sentence"    : 17,
        "questionmark"       : 18,
        "exclamationmark"    : 19,
        "fullstop"           : 20,
        "word-boundary"      : 21,

        # PLACE
        "dental"             : 22,
        "postalveolar"       : 23,
        "velar"              : 24,
        "palatal"            : 25,
        "glottal"            : 26,
        "uvular"             : 27,
        "labiodental"        : 28,
        "labial-velar"       : 29,
        "alveolar"           : 30,
        "bilabial"           : 31,
        "alveolopalatal"     : 32,
        "retroflex"          : 33,
        "pharyngal"          : 34,
        "epiglottal"         : 35,

        # TONGUE POSITION
        "central"            : 36,
        "back"               : 37,
        "front_central"      : 38,
        "front"              : 39,
        "central_back"       : 40,

        # MOUTH OPENNESS
        "mid"                : 41,
        "close-mid"          : 42,
        "close"              : 43,
        "open-mid"           : 44,
        "close_close-mid"    : 45,
        "open-mid_open"      : 46,
        "open"               : 47,

        # MOUTH SHAPE
        "rounded"            : 48,
        "unrounded"          : 49,

        # MANNER
        "plosive"            : 50,
        "nasal"              : 51,
        "approximant"        : 52,
        "trill"              : 53,
        "flap"               : 54,
        "fricative"          : 55,
        "lateral-approximant": 56,
        "implosive"          : 57,
        "vibrant"            : 58,
        "click"              : 59,
        "ejective"           : 60,

        # TYPE
        "aspirated"          : 61,
        "unvoiced"           : 62,
        "voiced"             : 63,
    }

def pad_list(xs, pad_value):
    """
    Perform padding for the list of tensors.

    Args:
        xs (List): List of Tensors [(T_1, `*`), (T_2, `*`), ..., (T_B, `*`)].
        pad_value (float): Value for padding.

    Returns:
        Tensor: Padded tensor (B, Tmax, `*`).

    """
    n_batch = len(xs)
    max_len = max(x.size(0) for x in xs)
    pad = xs[0].new(n_batch, max_len, *xs[0].size()[1:]).fill_(pad_value)

    for i in range(n_batch):
        pad[i, : xs[i].size(0)] = xs[i]

    return pad

def integrate_with_utt_embed(hs, utt_embeddings, projection, embedding_training):
    if not embedding_training:
        # concat hidden states with spk embeds and then apply projection
        embeddings_expanded = torch.nn.functional.normalize(utt_embeddings).unsqueeze(1).expand(-1, hs.size(1), -1)
        hs = projection(torch.cat([hs, embeddings_expanded], dim=-1))
    else:
        # in this case we don't want to normalize the embeddings to not impair the gradient flow
        hs = projection(hs, utt_embeddings)
    return hs

def repeat(N, fn):
    """
    Repeat module N times.

    Args:
        N (int): Number of repeat time.
        fn (Callable): Function to generate module.

    Returns:
        MultiSequential: Repeated model instance.
    """
    return MultiSequential(*[fn(n) for n in range(N)])

def _scale_variance(sequence, scale):
    if scale == 1.0:
        return sequence
    average = sequence[0][sequence[0] != 0.0].mean()
    sequence = sequence - average  # center sequence around 0
    sequence = sequence * scale  # scale the variance
    sequence = sequence + average  # move center back to original with changed variance
    for sequence_index in range(len(sequence[0][0])):
        if sequence[0][0][sequence_index] < 0.0:
            sequence[0][0][sequence_index] = 0.0
    return sequence

def smooth_time_series(matrix, n_neighbors):
    """
    Smooth a 2D matrix along the time axis using a moving average.

    Parameters:
    - matrix (torch.Tensor): Input matrix (2D tensor) representing the time series.
    - n_neighbors (int): Number of neighboring rows to include in the moving average.

    Returns:
    - torch.Tensor: Smoothed matrix.
    """
    smoothed_matrix = torch.zeros_like(matrix)
    for i in range(matrix.size(0)):
        lower = max(0, i - n_neighbors)
        upper = min(matrix.size(0), i + n_neighbors + 1)
        smoothed_matrix[i] = torch.mean(matrix[lower:upper], dim=0)

    return smoothed_matrix

def make_near_zero_to_zero(sequence):
    for index in range(len(sequence)):
        if sequence[index] < 0.2:
            sequence[index] = 0.0
    return sequence

def get_language_id(language):
    return torch.LongTensor([iso_code_ids[language]])

def float2pcm(sig, dtype='int16'):
    """
    https://gist.github.com/HudsonHuang/fbdf8e9af7993fe2a91620d3fb86a182
    """
    sig = np.asarray(sig)
    if sig.dtype.kind != 'f':
        raise TypeError("'sig' must be a float array")
    dtype = np.dtype(dtype)
    if dtype.kind not in 'iu':
        raise TypeError("'dtype' must be an integer type")
    i = np.iinfo(dtype)
    abs_max = 2 ** (i.bits - 1)
    offset = i.min + abs_max
    return (sig * abs_max + offset).clip(i.min, i.max).astype(dtype)


class ArticulatoryCombinedTextFrontend:

    def __init__(self,
                 language,
                 use_explicit_eos=True,
                 use_lexical_stress=True,
                 silent=True,
                 add_silence_to_end=True,
                 use_word_boundaries=True,
                 device="cpu"):
        """
        Mostly preparing ID lookups
        """

        # this locks the device, so it has to happen here and not at the top
        from transphone.g2p import read_g2p

        self.language = language
        self.use_explicit_eos = use_explicit_eos
        self.use_stress = use_lexical_stress
        self.add_silence_to_end = add_silence_to_end
        self.use_word_boundaries = use_word_boundaries

        register_to_height = {
            "˥": 5,
            "˦": 4,
            "˧": 3,
            "˨": 2,
            "˩": 1
        }
        self.rising_perms = list()
        self.falling_perms = list()
        self.peaking_perms = list()
        self.dipping_perms = list()

        for first_tone in ["˥", "˦", "˧", "˨", "˩"]:
            for second_tone in ["˥", "˦", "˧", "˨", "˩"]:
                if register_to_height[first_tone] > register_to_height[second_tone]:
                    self.falling_perms.append(first_tone + second_tone)
                else:
                    self.rising_perms.append(first_tone + second_tone)
                for third_tone in ["˥", "˦", "˧", "˨", "˩"]:
                    if register_to_height[first_tone] > register_to_height[second_tone] < register_to_height[third_tone]:
                        self.dipping_perms.append(first_tone + second_tone + third_tone)
                    elif register_to_height[first_tone] < register_to_height[second_tone] > register_to_height[third_tone]:
                        self.peaking_perms.append(first_tone + second_tone + third_tone)

        if language == "eng" or language == "en-us":
            self.g2p_lang = "en-us"  # English as spoken in USA
            self.expand_abbreviations = english_text_expansion
            self.phonemizer = "espeak"

        elif language == "deu":
            self.g2p_lang = "de"  # German
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ell":
            self.g2p_lang = "el"  # Greek
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "spa":
            self.g2p_lang = "es"  # Spanish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "spa-lat":
            self.g2p_lang = "es-419"  # Spanish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "fin":
            self.g2p_lang = "fi"  # Finnish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "rus":
            self.g2p_lang = "ru"  # Russian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "hun":
            self.g2p_lang = "hu"  # Hungarian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "nld":
            self.g2p_lang = "nl"  # Dutch
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "fra":
            self.g2p_lang = "fr-fr"  # French
            self.expand_abbreviations = remove_french_spacing
            self.phonemizer = "espeak"

        elif language == "fr-be":
            self.g2p_lang = "fr-be"  # French
            self.expand_abbreviations = remove_french_spacing
            self.phonemizer = "espeak"

        elif language == "fr-sw":
            self.g2p_lang = "fr-ch"  # French
            self.expand_abbreviations = remove_french_spacing
            self.phonemizer = "espeak"

        elif language == "ita":
            self.g2p_lang = "it"  # Italian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "por":
            self.g2p_lang = "pt"  # Portuguese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "pt-br":
            self.g2p_lang = "pt-br"  # Portuguese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "pol":
            self.g2p_lang = "pl"  # Polish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "cmn":
            self.g2p_lang = "cmn"  # Mandarin
            self.expand_abbreviations = convert_kanji_to_pinyin_mandarin
            self.phonemizer = "dragonmapper"

        elif language == "vie":
            self.g2p_lang = "vi"  # Northern Vietnamese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "vi-ctr":
            self.g2p_lang = "vi-vn-x-central"  # Central Vietnamese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "vi-so":
            self.g2p_lang = "vi-vn-x-south"  # Southern Vietnamese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ukr":
            self.g2p_lang = "uk"  # Ukrainian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "pes":
            self.g2p_lang = "fa"  # Western Farsi
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "afr":
            self.g2p_lang = "af"  # Afrikaans
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "aln":
            self.g2p_lang = "sq"  # Albanian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "amh":
            self.g2p_lang = "am"  # Amharic
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "arb":
            self.g2p_lang = "ar"  # Arabic
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "arg":
            self.g2p_lang = "an"  # Aragonese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "hye":
            self.g2p_lang = "hy"  # East Armenian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "hyw":
            self.g2p_lang = "hyw"  # West Armenian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "azj":
            self.g2p_lang = "az"  # Azerbaijani
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "bak":
            self.g2p_lang = "ba"  # Bashkir
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "eus":
            self.g2p_lang = "eu"  # Basque
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "bel":
            self.g2p_lang = "be"  # Belarusian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ben":
            self.g2p_lang = "bn"  # Bengali
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "bpy":
            self.g2p_lang = "bpy"  # Bishnupriya Manipuri
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "bos":
            self.g2p_lang = "bs"  # Bosnian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "bul":
            self.g2p_lang = "bg"  # Bulgarian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "mya":
            self.g2p_lang = "my"  # Burmese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "chr":
            self.g2p_lang = "chr"  # Cherokee
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "yue":
            self.g2p_lang = "yue"  # Chinese	Cantonese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "hak":
            self.g2p_lang = "hak"  # Chinese	Hakka
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "haw":
            self.g2p_lang = "haw"  # Hawaiian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "hrv":
            self.g2p_lang = "hr"  # Croatian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ces":
            self.g2p_lang = "cs"  # Czech
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "dan":
            self.g2p_lang = "da"  # Danish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ekk":
            self.g2p_lang = "et"  # Estonian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "gle":
            self.g2p_lang = "ga"  # Gaelic	Irish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "gla":
            self.g2p_lang = "gd"  # Gaelic	Scottish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "en-sc":
            self.g2p_lang = "en-gb-scotland"
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "kat":
            self.g2p_lang = "ka"  # Georgian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "kal":
            self.g2p_lang = "kl"  # Greenlandic
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "guj":
            self.g2p_lang = "gu"  # Gujarati
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "heb":
            self.g2p_lang = "he"  # Hebrew
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "hin":
            self.g2p_lang = "hi"  # Hindi
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "isl":
            self.g2p_lang = "is"  # Icelandic
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ind":
            self.g2p_lang = "id"  # Indonesian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "jpn":
            import pykakasi

            self.kakasi = pykakasi.Kakasi()  # this is not a satisfactory solution, but it is the best one I could come up with so far.
            self.expand_abbreviations = lambda x: " ".join([chunk["hepburn"] for chunk in self.kakasi.convert(x)])
            self.g2p_lang = language
            self.phonemizer = "transphone"
            self.transphone = read_g2p(device=device)

        elif language == "kan":
            self.g2p_lang = "kn"  # Kannada
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "knn":
            self.g2p_lang = "kok"  # Konkani
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "kor":
            self.g2p_lang = "ko"  # Korean
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ckb":
            self.g2p_lang = "ku"  # Kurdish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "kaz":
            self.g2p_lang = "kk"  # Kazakh
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "kir":
            self.g2p_lang = "ky"  # Kyrgyz
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "lat":
            self.g2p_lang = "la"  # Latin
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ltz":
            self.g2p_lang = "lb"  # Luxembourgish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "lvs":
            self.g2p_lang = "lv"  # Latvian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "lit":
            self.g2p_lang = "lt"  # Lithuanian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "mri":
            self.g2p_lang = "mi"  # Māori
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "mkd":
            self.g2p_lang = "mk"  # Macedonian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "zlm":
            self.g2p_lang = "ms"  # Malay
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "mal":
            self.g2p_lang = "ml"  # Malayalam
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "mlt":
            self.g2p_lang = "mt"  # Maltese
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "mar":
            self.g2p_lang = "mr"  # Marathi
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "nci":
            self.g2p_lang = "nci"  # Nahuatl
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "npi":
            self.g2p_lang = "ne"  # Nepali
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "nob":
            self.g2p_lang = "nb"  # Norwegian Bokmål
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "nog":
            self.g2p_lang = "nog"  # Nogai
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ory":
            self.g2p_lang = "or"  # Oriya
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "gaz":
            self.g2p_lang = "om"  # Oromo
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "pap":
            self.g2p_lang = "pap"  # Papiamento
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "pan":
            self.g2p_lang = "pa"  # Punjabi
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "ron":
            self.g2p_lang = "ro"  # Romanian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "lav":
            self.g2p_lang = "ru-lv"  # Russian	Latvia
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "srp":
            self.g2p_lang = "sr"  # Serbian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tsn":
            self.g2p_lang = "tn"  # Setswana
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "snd":
            self.g2p_lang = "sd"  # Sindhi
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "slk":
            self.g2p_lang = "sk"  # Slovak
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "slv":
            self.g2p_lang = "sl"  # Slovenian
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "smj":
            self.g2p_lang = "smj"  # Lule Saami
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "swh":
            self.g2p_lang = "sw"  # Swahili
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "swe":
            self.g2p_lang = "sv"  # Swedish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tam":
            self.g2p_lang = "ta"  # Tamil
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tha":
            self.g2p_lang = "th"  # Thai
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tuk":
            self.g2p_lang = "tk"  # Turkmen
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tat":
            self.g2p_lang = "tt"  # Tatar
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tel":
            self.g2p_lang = "te"  # Telugu
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "tur":
            self.g2p_lang = "tr"  # Turkish
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "uig":
            self.g2p_lang = "ug"  # Uyghur
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "urd":
            self.g2p_lang = "ur"  # Urdu
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "uzn":
            self.g2p_lang = "uz"  # Uzbek
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        elif language == "cym":
            self.g2p_lang = "cy"  # Welsh
            self.expand_abbreviations = lambda x: x
            self.phonemizer = "espeak"

        else:
            # blanket solution for the rest
            print("Using Transphone. A specialized phonemizer might work better.")
            self.g2p_lang = language
            self.phonemizer = "transphone"
            self.expand_abbreviations = lambda x: x
            self.transphone = read_g2p(device=device)

        # remember to also update get_language_id() below when adding something here, as well as the get_example_sentence function

        if self.phonemizer == "espeak":
            # try:
            #     self.phonemizer_backend = EspeakBackend(language=self.g2p_lang,
            #                                             punctuation_marks=';:,.!?¡¿—…()"«»“”~/。【】、‥،؟“”؛',
            #                                             preserve_punctuation=True,
            #                                             language_switch='remove-flags',
            #                                             with_stress=self.use_stress,
            #                                             logger=logging.getLogger(__file__))
            # except RuntimeError:
            # print("Error in loading espeak! \n"
            #         "Maybe espeak is not installed on your system? \n"
            #         "Falling back to transphone.")
            from transphone.g2p import read_g2p
            self.g2p_lang = self.language
            self.phonemizer = "transphone"
            self.expand_abbreviations = lambda x: x
            self.transphone = read_g2p()
            
        self.phone_to_vector = generate_feature_table()
        self.phone_to_id = get_phone_to_id()
        self.id_to_phone = {v: k for k, v in self.phone_to_id.items()}
        self.text_vector_to_phone_cache = dict()

    @staticmethod
    def get_example_sentence(lang):
        if lang == "eng":
            return "This is a complex sentence, it even has a pause!"
        elif lang == "deu":
            return "Dies ist ein komplexer Satz, er hat sogar eine Pause!"
        elif lang == "ell":
            return "Αυτή είναι μια σύνθετη πρόταση, έχει ακόμη και παύση!"
        elif lang == "spa":
            return "Esta es una oración compleja, ¡incluso tiene una pausa!"
        elif lang == "fin":
            return "Tämä on monimutkainen lause, sillä on jopa tauko!"
        elif lang == "rus":
            return "Это сложное предложение, в нем даже есть пауза!"
        elif lang == "hun":
            return "Ez egy összetett mondat, még szünet is van benne!"
        elif lang == "nld":
            return "Dit is een complexe zin, er zit zelfs een pauze in!"
        elif lang == "fra":
            return "C'est une phrase complexe, elle a même une pause !"
        elif lang == "por":
            return "Esta é uma frase complexa, tem até uma pausa!"
        elif lang == "pol":
            return "To jest zdanie złożone, ma nawet pauzę!"
        elif lang == "ita":
            return "Questa è una frase complessa, ha anche una pausa!"
        elif lang == "cmn":
            return "这是一个复杂的句子，它甚至包含一个停顿。"
        elif lang == "vie":
            return "Đây là một câu phức tạp, nó thậm chí còn chứa một khoảng dừng."
        else:
            print(f"No example sentence specified for the language: {lang}\n "
                  f"Please specify an example sentence in the get_example_sentence function in Preprocessing/TextFrontend to track your progress.")
            return None

    def string_to_tensor(self, text, view=False, device="cpu", handle_missing=True, input_phonemes=False):
        """
        Fixes unicode errors, expands some abbreviations,
        turns graphemes into phonemes and then vectorizes
        the sequence as articulatory features
        """
        if input_phonemes:
            phones = text
        else:
            phones = self.get_phone_string(text=text, include_eos_symbol=True, for_feature_extraction=True)
        phones = phones.replace("ɚ", "ə").replace("ᵻ", "ɨ")
        if view:
            print("Phonemes: \n{}\n".format(phones))
        phones_vector = list()
        # turn into numeric vectors
        stressed_flag = False

        for char in phones:
            # affects following phoneme -----------------
            if char.strip() == '\u02C8':
                # primary stress
                stressed_flag = True
            # affects previous phoneme -----------------
            elif char.strip() == '\u02D0':
                # lengthened
                phones_vector[-1][get_feature_to_index_lookup()["lengthened"]] = 1
            elif char.strip() == '\u02D1':
                # half length
                phones_vector[-1][get_feature_to_index_lookup()["half-length"]] = 1
            elif char.strip() == '\u0306':
                # shortened
                phones_vector[-1][get_feature_to_index_lookup()["shortened"]] = 1
            elif char.strip() == '̃' and phones_vector[-1][get_feature_to_index_lookup()["nasal"]] != 1:
                # nasalized (vowel)
                phones_vector[-1][get_feature_to_index_lookup()["nasal"]] = 2
            elif char.strip() == "̧" != phones_vector[-1][get_feature_to_index_lookup()["palatal"]] != 1:
                # palatalized
                phones_vector[-1][get_feature_to_index_lookup()["palatal"]] = 2
            elif char.strip() == "ʷ" and phones_vector[-1][get_feature_to_index_lookup()["labial-velar"]] != 1:
                # labialized
                phones_vector[-1][get_feature_to_index_lookup()["labial-velar"]] = 2
            elif char.strip() == "ʰ" and phones_vector[-1][get_feature_to_index_lookup()["aspirated"]] != 1:
                # aspirated
                phones_vector[-1][get_feature_to_index_lookup()["aspirated"]] = 2
            elif char.strip() == "ˠ" and phones_vector[-1][get_feature_to_index_lookup()["velar"]] != 1:
                # velarized
                phones_vector[-1][get_feature_to_index_lookup()["velar"]] = 2
            elif char.strip() == "ˁ" and phones_vector[-1][get_feature_to_index_lookup()["pharyngal"]] != 1:
                # pharyngealized
                phones_vector[-1][get_feature_to_index_lookup()["pharyngal"]] = 2
            elif char.strip() == "ˀ" and phones_vector[-1][get_feature_to_index_lookup()["glottal"]] != 1:
                # glottalized
                phones_vector[-1][get_feature_to_index_lookup()["glottal"]] = 2
            elif char.strip() == "ʼ" and phones_vector[-1][get_feature_to_index_lookup()["ejective"]] != 1:
                # ejective
                phones_vector[-1][get_feature_to_index_lookup()["ejective"]] = 2
            elif char.strip() == "̹" and phones_vector[-1][get_feature_to_index_lookup()["rounded"]] != 1:
                # rounding
                phones_vector[-1][get_feature_to_index_lookup()["rounded"]] = 2
            elif char.strip() == "̞" and phones_vector[-1][get_feature_to_index_lookup()["open"]] != 1:
                # open
                phones_vector[-1][get_feature_to_index_lookup()["open"]] = 2
            elif char.strip() == "̪" and phones_vector[-1][get_feature_to_index_lookup()["dental"]] != 1:
                # dental
                phones_vector[-1][get_feature_to_index_lookup()["dental"]] = 2
            elif char.strip() == "̬" and phones_vector[-1][get_feature_to_index_lookup()["voiced"]] != 1:
                # voiced
                phones_vector[-1][get_feature_to_index_lookup()["voiced"]] = 2
            elif char.strip() == "̝" and phones_vector[-1][get_feature_to_index_lookup()["close"]] != 1:
                # closed
                phones_vector[-1][get_feature_to_index_lookup()["close"]] = 2
            elif char.strip() == "̰" and phones_vector[-1][get_feature_to_index_lookup()["glottal"]] != 1 and phones_vector[-1][get_feature_to_index_lookup()["epiglottal"]] != 1:
                # laryngalization
                phones_vector[-1][get_feature_to_index_lookup()["glottal"]] = 2
                phones_vector[-1][get_feature_to_index_lookup()["epiglottal"]] = 2
            elif char.strip() == "̈" and phones_vector[-1][get_feature_to_index_lookup()["central"]] != 1:
                # centralization
                phones_vector[-1][get_feature_to_index_lookup()["central"]] = 2
            elif char.strip() == "̜" and phones_vector[-1][get_feature_to_index_lookup()["unrounded"]] != 1:
                # unrounded
                phones_vector[-1][get_feature_to_index_lookup()["unrounded"]] = 2
            elif char.strip() == "̥" and phones_vector[-1][get_feature_to_index_lookup()["unvoiced"]] != 1:
                # voiceless
                phones_vector[-1][get_feature_to_index_lookup()["unvoiced"]] = 2
            elif char.strip() == "˥":
                # very high tone
                phones_vector[-1][get_feature_to_index_lookup()["very-high-tone"]] = 1
            elif char.strip() == "˦":
                # high tone
                phones_vector[-1][get_feature_to_index_lookup()["high-tone"]] = 1
            elif char.strip() == "˧":
                # mid tone
                phones_vector[-1][get_feature_to_index_lookup()["mid-tone"]] = 1
            elif char.strip() == "˨":
                # low tone
                phones_vector[-1][get_feature_to_index_lookup()["low-tone"]] = 1
            elif char.strip() == "˩":
                # very low tone
                phones_vector[-1][get_feature_to_index_lookup()["very-low-tone"]] = 1
            elif char.strip() == "⭧":
                # rising tone
                phones_vector[-1][get_feature_to_index_lookup()["rising-tone"]] = 1
            elif char.strip() == "⭨":
                # falling tone
                phones_vector[-1][get_feature_to_index_lookup()["falling-tone"]] = 1
            elif char.strip() == "⮁":
                # peaking tone
                phones_vector[-1][get_feature_to_index_lookup()["peaking-tone"]] = 1
            elif char.strip() == "⮃":
                # dipping tone
                phones_vector[-1][get_feature_to_index_lookup()["dipping-tone"]] = 1
            else:
                if handle_missing:
                    try:
                        phones_vector.append(self.phone_to_vector[char].copy())
                    except KeyError:
                        print("unknown phoneme: {}".format(char))
                else:
                    phones_vector.append(self.phone_to_vector[char].copy())  # leave error handling to elsewhere
                # the following lines try to emulate whispering by removing all voiced features
                # phones_vector[-1][get_feature_to_index_lookup()["voiced"]] = 0
                # phones_vector[-1][get_feature_to_index_lookup()["unvoiced"]] = 1
                # the following lines explore what would happen, if the system is told to produce sounds a human cannot
                # for dim, _ in enumerate(phones_vector[-1]):
                #     phones_vector[-1][dim] = 1
                if stressed_flag:
                    stressed_flag = False
                    phones_vector[-1][get_feature_to_index_lookup()["stressed"]] = 1

        return torch.Tensor(phones_vector, device=device)

    def get_phone_string(self, text, include_eos_symbol=True, for_feature_extraction=False, for_plot_labels=False):
        if text == "":
            return ""
        # expand abbreviations
        utt = self.expand_abbreviations(text)

        # convert the graphemes to phonemes here
        if self.phonemizer == "espeak":
            try:
                phones = self.phonemizer_backend.phonemize([utt], strip=True)[0]  # To use a different phonemizer, this is the only line that needs to be exchanged
            except:
                print(f"There was an error with espeak. \nFalling back to transphone.\nSentence: {utt} \nLanguage {self.g2p_lang}")
                from transphone.g2p import read_g2p
                self.g2p_lang = self.language
                self.phonemizer = "transphone"
                self.expand_abbreviations = lambda x: x
                self.transphone = read_g2p()
                return self.get_phone_string(text, include_eos_symbol, for_feature_extraction, for_plot_labels)
        elif self.phonemizer == "transphone":
            replacements = [
                # punctuation in languages with non-latin script
                ("。", "~"),
                ("，", "~"),
                ("【", '~'),
                ("】", '~'),
                ("、", "~"),
                ("‥", "~"),
                ("؟", "~"),
                ("،", "~"),
                ("“", '~'),
                ("”", '~'),
                ("؛", "~"),
                ("《", '~'),
                ("》", '~'),
                ("？", "~"),
                ("！", "~"),
                (" ：", "~"),
                (" ；", "~"),
                ("－", "~"),
                ("·", " "),
                ("`", ""),
                # symbols that indicate a pause or silence
                ('"', "~"),
                (" - ", "~ "),
                ("- ", "~ "),
                ("-", ""),
                ("…", "~"),
                (":", "~"),
                (";", "~"),
                (",", "~")  # make sure this remains the final one when adding new ones
            ]
            for replacement in replacements:
                utt = utt.replace(replacement[0], replacement[1])
            utt = re.sub("~+", "~", utt)
            utt = re.sub(r"\s+", " ", utt)
            utt = re.sub(r"\.+", ".", utt)
            chunk_list = list()
            for chunk in utt.split("~"):
                # unfortunately the transphone tokenizer is not suited for any languages besides English it seems
                # this is not much better, but maybe a little.
                word_list = list()
                for word_by_whitespace in chunk.split():
                    word_list.append(self.transphone.inference(word_by_whitespace, self.g2p_lang))
                chunk_list.append(" ".join(["".join(word) for word in word_list]))
            phones = "~ ".join(chunk_list)
        elif self.phonemizer == "dragonmapper":
            phones = pinyin_to_ipa(utt)

        # Unfortunately tonal languages don't agree on the tone, most tonal
        # languages use different tones denoted by different numbering
        # systems. At this point in the script, it is attempted to unify
        # them all to the tones in the IPA standard.
        if self.g2p_lang == "vi":
            phones = phones.replace('1', "˧")
            phones = phones.replace('2', "˨˩")
            phones = phones.replace('ɜ', "˧˥")  # I'm fairly certain that this is a bug in espeak and ɜ is meant to be 3
            phones = phones.replace('3', "˧˥")  # I'm fairly certain that this is a bug in espeak and ɜ is meant to be 3
            phones = phones.replace('4', "˦˧˥")
            phones = phones.replace('5', "˧˩˧")
            phones = phones.replace('6', "˧˩˨ʔ")  # very weird tone, because the tone introduces another phoneme
            phones = phones.replace('7', "˧")
        elif self.g2p_lang == "yue":
            phones = phones.replace('1', "˥")
            phones = phones.replace('2', "˧˥")
            phones = phones.replace('3', "˧")
            phones = phones.replace('4', "˧˩")
            phones = phones.replace('5', "˩˧")
            phones = phones.replace('6', "˨")
        # more of this handling for more tonal languages can be added here, simply make an elif statement and check for the language.
        return self.postprocess_phoneme_string(phones, for_feature_extraction, include_eos_symbol, for_plot_labels)

    def postprocess_phoneme_string(self, phoneme_string, for_feature_extraction, include_eos_symbol, for_plot_labels):
        """
        Takes as input a phoneme string and processes it to work best with the way we represent phonemes as featurevectors
        """
        replacements = [
            # punctuation in languages with non-latin script
            ("。", "."),
            ("，", ","),
            ("【", '"'),
            ("】", '"'),
            ("、", ","),
            ("‥", "…"),
            ("؟", "?"),
            ("،", ","),
            ("“", '"'),
            ("”", '"'),
            ("؛", ","),
            ("《", '"'),
            ("》", '"'),
            ("？", "?"),
            ("！", "!"),
            (" ：", ":"),
            (" ；", ";"),
            ("－", "-"),
            ("·", " "),
            # latin script punctuation
            ("/", " "),
            ("—", ""),
            ("(", "~"),
            (")", "~"),
            ("...", "…"),
            ("\n", ", "),
            ("\t", " "),
            ("¡", ""),
            ("¿", ""),
            ("«", '"'),
            ("»", '"'),
            # unifying some phoneme representations
            ("N", "ŋ"),  # somehow transphone doesn't transform this to IPA
            ("ɫ", "l"),  # alveolopalatal
            ("ɚ", "ə"),
            ("g", "ɡ"),
            ("ε", "e"),
            ("ʦ", "ts"),
            ("ˤ", "ˁ"),
            ('ᵻ', 'ɨ'),
            ("ɧ", "ç"),  # velopalatal
            ("ɥ", "j"),  # labiopalatal
            ("ɬ", "s"),  # lateral
            ("ɮ", "z"),  # lateral
            ('ɺ', 'ɾ'),  # lateral
            ('ʲ', 'j'),  # decomposed palatalization
            ('\u02CC', ""),  # secondary stress
            ('\u030B', "˥"),
            ('\u0301', "˦"),
            ('\u0304', "˧"),
            ('\u0300', "˨"),
            ('\u030F', "˩"),
            ('\u0302', "⭨"),
            ('\u030C', "⭧"),
            ("꜖", "˩"),
            ("꜕", "˨"),
            ("꜔", "˧"),
            ("꜓", "˦"),
            ("꜒", "˥"),
            # symbols that indicate a pause or silence
            ('"', "~"),
            (" - ", "~ "),
            ("- ", "~ "),
            ("-", ""),
            ("…", "."),
            (":", "~"),
            (";", "~"),
            (",", "~")  # make sure this remains the final one when adding new ones
        ]
        unsupported_ipa_characters = {'̙', '̯', '̤', '̩', '̠', '̟', 'ꜜ', '̽', '|', '•', '↘',
                                      '‖', '‿', 'ᷝ', 'ᷠ', '̚', '↗', 'ꜛ', '̻', '̘', '͡', '̺'}
        #  https://en.wikipedia.org/wiki/IPA_number
        for char in unsupported_ipa_characters:
            replacements.append((char, ""))

        if not for_feature_extraction:
            # in case we want to plot etc., we only need the segmental units, so we remove everything else.
            replacements = replacements + [
                ('\u02C8', ""),  # primary stress
                ('\u02D0', ""),  # lengthened
                ('\u02D1', ""),  # half-length
                ('\u0306', ""),  # shortened
                ("˥", ""),  # very high tone
                ("˦", ""),  # high tone
                ("˧", ""),  # mid tone
                ("˨", ""),  # low tone
                ("˩", ""),  # very low tone
                ('\u030C', ""),  # rising tone
                ('\u0302', ""),  # falling tone
                ('⭧', ""),  # rising
                ('⭨', ""),  # falling
                ('⮃', ""),  # dipping
                ('⮁', ""),  # peaking
                ('̃', ""),  # nasalizing
                ("̧", ""),  # palatalized
                ("ʷ", ""),  # labialized
                ("ʰ", ""),  # aspirated
                ("ˠ", ""),  # velarized
                ("ˁ", ""),  # pharyngealized
                ("ˀ", ""),  # glottalized
                ("ʼ", ""),  # ejective
                ("̹", ""),  # rounding
                ("̞", ""),  # open
                ("̪", ""),  # dental
                ("̬", ""),  # voiced
                ("̝", ""),  # closed
                ("̰", ""),  # laryngalization
                ("̈", ""),  # centralization
                ("̜", ""),  # unrounded
                ("̥", ""),  # voiceless
            ]
        for replacement in replacements:
            phoneme_string = phoneme_string.replace(replacement[0], replacement[1])
        phones = re.sub("~+", "~", phoneme_string)
        phones = re.sub(r"\s+", " ", phones)
        phones = re.sub(r"\.+", ".", phones)
        phones = phones.lstrip("~").rstrip("~")

        # peaking tones
        for peaking_perm in self.peaking_perms:
            phones = phones.replace(peaking_perm, "⮁".join(peaking_perm))
        # dipping tones
        for dipping_perm in self.dipping_perms:
            phones = phones.replace(dipping_perm, "⮃".join(dipping_perm))
        # rising tones
        for rising_perm in self.rising_perms:
            phones = phones.replace(rising_perm, "⭧".join(rising_perm))
        # falling tones
        for falling_perm in self.falling_perms:
            phones = phones.replace(falling_perm, "⭨".join(falling_perm))

        if self.add_silence_to_end:
            phones += "~"  # adding a silence in the end during inference produces more natural sounding prosody
        if include_eos_symbol:
            phones += "#"
        if not self.use_word_boundaries:
            phones = phones.replace(" ", "")
        if for_plot_labels:
            phones = phones.replace(" ", "|")

        phones = "~" + phones
        phones = re.sub("~+", "~", phones)

        return phones

    def text_vectors_to_id_sequence(self, text_vector):
        tokens = list()
        for vector in text_vector:
            if vector[get_feature_to_index_lookup()["word-boundary"]] == 0:
                # we don't include word boundaries when performing alignment, since they are not always present in audio.
                features = vector.cpu().numpy().tolist()
                immutable_vector = tuple(features)
                if immutable_vector in self.text_vector_to_phone_cache:
                    tokens.append(self.phone_to_id[self.text_vector_to_phone_cache[immutable_vector]])
                    continue
                features = features[13:]
                # the first 12 dimensions are for modifiers, so we ignore those when trying to find the phoneme in the ID lookup
                for index in range(len(features)):
                    if features[index] == 2:
                        # we remove all features that stem from a modifier, so we can map back to the unmodified sound
                        features[index] = 0
                for phone in self.phone_to_vector:
                    if features == self.phone_to_vector[phone][13:]:
                        tokens.append(self.phone_to_id[phone])
                        self.text_vector_to_phone_cache[immutable_vector] = phone
                        # this is terribly inefficient, but it's fine, since we're building a cache over time that makes this instant
                        break
        return tokens

  
class RotaryPositionalEmbeddings(nn.Module):
    """
    ## RoPE module

    Rotary encoding transforms pairs of features by rotating in the 2D plane.
    That is, it organizes the $d$ features as $\frac{d}{2}$ pairs.
    Each pair can be considered a coordinate in a 2D plane, and the encoding will rotate it
    by an angle depending on the position of the token.
    """

    def __init__(self, d: int, base: int = 10_000):
        r"""
        * `d` is the number of features $d$
        * `base` is the constant used for calculating $\Theta$
        """
        super().__init__()

        self.base = base
        self.d = int(d)
        self.cos_cached = None
        self.sin_cached = None

    def _build_cache(self, x: torch.Tensor):
        r"""
        Cache $\cos$ and $\sin$ values
        """
        # Return if cache is already built
        if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
            return

        # Get sequence length
        seq_len = x.shape[0]

        # $\Theta = {\theta_i = 10000^{-\frac{2(i-1)}{d}}, i \in [1, 2, ..., \frac{d}{2}]}$
        theta = 1.0 / (self.base ** (torch.arange(0, self.d, 2).float() / self.d)).to(x.device)

        # Create position indexes `[0, 1, ..., seq_len - 1]`
        seq_idx = torch.arange(seq_len, device=x.device).float().to(x.device)

        # Calculate the product of position index and $\theta_i$
        idx_theta = torch.einsum("n,d->nd", seq_idx, theta)

        # Concatenate so that for row $m$ we have
        # $[m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}, m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}]$
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=1)

        # Cache them
        self.cos_cached = idx_theta2.cos()[:, None, None, :]
        self.sin_cached = idx_theta2.sin()[:, None, None, :]

    def _neg_half(self, x: torch.Tensor):
        # $\frac{d}{2}$
        d_2 = self.d // 2

        # Calculate $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        return torch.cat([-x[:, :, :, d_2:], x[:, :, :, :d_2]], dim=-1)

    def forward(self, x: torch.Tensor):
        """
        * `x` is the Tensor at the head of a key or a query with shape `[seq_len, batch_size, n_heads, d]`
        """
        # Cache $\cos$ and $\sin$ values
        x = x.permute(2, 0, 1, 3)  # b h t d -> t b h d

        self._build_cache(x)

        # Split the features, we can choose to apply rotary embeddings only to a partial set of features.
        x_rope, x_pass = x[..., : self.d], x[..., self.d:]

        # Calculate
        # $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        neg_half_x = self._neg_half(x_rope)

        x_rope = (x_rope * self.cos_cached[: x.shape[0]]) + (neg_half_x * self.sin_cached[: x.shape[0]])

        return torch.cat((x_rope, x_pass), dim=-1).permute(1, 2, 0, 3)  # t b h d -> b h t d


class FFN(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0., gin_channels=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.gin_channels = gin_channels

        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)
        self.act1 = nn.GELU(approximate="tanh")

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = self.act1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class MultiHeadAttention1(nn.Module):
    def __init__(self, channels, out_channels, n_heads, p_dropout=0.):
        super().__init__()
        assert channels % n_heads == 0

        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.p_dropout = p_dropout

        self.k_channels = channels // n_heads
        self.conv_q = torch.nn.Conv1d(channels, channels, 1)
        self.conv_k = torch.nn.Conv1d(channels, channels, 1)
        self.conv_v = torch.nn.Conv1d(channels, channels, 1)

        # from https://nn.labml.ai/transformers/rope/index.html
        self.query_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)
        self.key_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)

        self.conv_o = torch.nn.Conv1d(channels, out_channels, 1)
        self.drop = torch.nn.Dropout(p_dropout)

        torch.nn.init.xavier_uniform_(self.conv_q.weight)
        torch.nn.init.xavier_uniform_(self.conv_k.weight)
        torch.nn.init.xavier_uniform_(self.conv_v.weight)

    def forward(self, x, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(x)
        v = self.conv_v(x)

        x = self.attention(q, k, v, mask=attn_mask)

        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        query = self.query_rotary_pe(query)  # [b, n_head, t, c // n_head]
        key = self.key_rotary_pe(key)

        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=self.p_dropout if self.training else 0)
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)  # [b, n_h, t_t, d_k] -> [b, d, t_t]
        return output


class DiTConVBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    # modified from https://github.com/sh-lee-prml/HierSpeechpp/blob/main/modules.py#L390

    def __init__(self, hidden_channels, out_channels, filter_channels, num_heads, kernel_size=3, p_dropout=0.1, gin_channels=0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_channels + out_channels, elementwise_affine=False, eps=1e-6)
        self.attn = MultiHeadAttention1(hidden_channels + out_channels, hidden_channels + out_channels, num_heads, p_dropout)
        self.norm2 = nn.LayerNorm(hidden_channels + out_channels, elementwise_affine=False, eps=1e-6)
        self.mlp = FFN(hidden_channels + out_channels, hidden_channels + out_channels, filter_channels, kernel_size, p_dropout=p_dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.Linear(gin_channels, hidden_channels + out_channels) if gin_channels != hidden_channels + out_channels else nn.Identity(),
            nn.SiLU(),
            nn.Linear(hidden_channels + out_channels, 6 * (hidden_channels + out_channels), bias=True)
        )

    def forward(self, x, c, x_mask):
        """
        Args:
            x : [batch_size, channel, time]
            c : [batch_size, channel]
            x_mask : [batch_size, 1, time]
        return the same shape as x
        """
        x = x * x_mask
        attn_mask = x_mask.unsqueeze(1) * x_mask.unsqueeze(-1)  # shape: [batch_size, 1, time, time]
        # attn_mask = attn_mask.to(torch.bool)
        if c is not None:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).unsqueeze(2).chunk(6, dim=1)  # shape: [batch_size, channel, 1]
            x = x + gate_msa * self.attn(self.modulate(self.norm1(x.transpose(1, 2)).transpose(1, 2), shift_msa, scale_msa), attn_mask) * x_mask
            # x = x.masked_fill(~x_mask, 0.0)
            x = x + gate_mlp * self.mlp(self.modulate(self.norm2(x.transpose(1, 2)).transpose(1, 2), shift_mlp, scale_mlp), x_mask) * x_mask
        else:
            # no condition version
            x = x + self.attn(self.norm1(x.transpose(1, 2)).transpose(1, 2), attn_mask)
            x = x + self.mlp(self.norm1(x.transpose(1, 2)).transpose(1, 2), x_mask)  # TODO this is technically a bug, but it seems to work ok with the bug. Before the next major model is trained for a release, norm1 should be changed to norm2 in this line.
        return x

    @staticmethod
    def modulate(x, shift, scale):
        return x * (1 + scale) + shift


class DitWrapper(nn.Module):
    """ add FiLM layer to condition time embedding to DiT """

    def __init__(self, hidden_channels, out_channels, filter_channels, num_heads, kernel_size=3, p_dropout=0.1, gin_channels=0, time_channels=0):
        super().__init__()
        self.time_fusion = FiLMLayer(hidden_channels, out_channels, time_channels)
        self.conv1 = ConvNeXtBlock(hidden_channels, out_channels, filter_channels, gin_channels)
        self.conv2 = ConvNeXtBlock(hidden_channels, out_channels, filter_channels, gin_channels)
        self.conv3 = ConvNeXtBlock(hidden_channels, out_channels, filter_channels, gin_channels)
        self.block = DiTConVBlock(hidden_channels, out_channels, hidden_channels, num_heads, kernel_size, p_dropout, gin_channels)

    def forward(self, x, c, t, x_mask):
        x = self.time_fusion(x, t) * x_mask
        x = self.conv1(x, c, x_mask)
        x = self.conv2(x, c, x_mask)
        x = self.conv3(x, c, x_mask)
        x = self.block(x, c, x_mask)
        return x


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) layer
    Reference: https://arxiv.org/abs/1709.07871
    """

    def __init__(self, in_channels, out_channels, cond_channels):
        super(FiLMLayer, self).__init__()
        self.in_channels = in_channels
        self.film = nn.Conv1d(cond_channels, (in_channels + out_channels) * 2, 1)

    def forward(self, x, c):
        gamma, beta = torch.chunk(self.film(c.unsqueeze(2)), chunks=2, dim=1)
        return gamma * x + beta


class ConvNeXtBlock(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, gin_channels):
        super().__init__()
        self.dwconv = nn.Conv1d(in_channels + out_channels, in_channels + out_channels, kernel_size=7, padding=3, groups=in_channels + out_channels)
        self.norm = StyleAdaptiveLayerNorm(in_channels + out_channels, gin_channels)
        self.pwconv = nn.Sequential(nn.Linear(in_channels + out_channels, filter_channels),
                                    nn.GELU(),
                                    nn.Linear(filter_channels, in_channels + out_channels))

    def forward(self, x, c, x_mask) -> torch.Tensor:
        residual = x
        x = self.dwconv(x) * x_mask
        if c is not None:
            x = self.norm(x.transpose(1, 2), c)
        else:
            x = x.transpose(1, 2)
        x = self.pwconv(x).transpose(1, 2)
        x = residual + x
        return x * x_mask


class StyleAdaptiveLayerNorm(nn.Module):
    def __init__(self, in_channels, cond_channels):
        """
        Style Adaptive Layer Normalization (SALN) module.

        Parameters:
        in_channels: The number of channels in the input feature maps.
        cond_channels: The number of channels in the conditioning input.
        """
        super(StyleAdaptiveLayerNorm, self).__init__()
        self.in_channels = in_channels

        self.saln = nn.Linear(cond_channels, in_channels * 2, 1)
        self.norm = nn.LayerNorm(in_channels, elementwise_affine=False)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.saln.bias.data[:self.in_channels], 1)
        nn.init.constant_(self.saln.bias.data[self.in_channels:], 0)

    def forward(self, x, c):
        gamma, beta = torch.chunk(self.saln(c.unsqueeze(1)), chunks=2, dim=-1)
        return gamma * self.norm(x) + beta


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        assert self.dim % 2 == 0, "SinusoidalPosEmb requires dim to be even"

    def forward(self, x, scale=1000):
        if x.ndim < 1:
            x = x.unsqueeze(0)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device).float() * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Linear(in_channels, filter_channels),
            nn.SiLU(inplace=True),
            nn.Linear(filter_channels, out_channels)
        )

    def forward(self, x):
        return self.layer(x)


class Decoder(nn.Module):
    # reference: https://github.com/shivammehta25/Matcha-TTS/blob/main/matcha/models/components/decoder.py
    def __init__(self, hidden_channels, out_channels, filter_channels, dropout=0.05, n_layers=1, n_heads=4, kernel_size=3, gin_channels=0):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels

        self.time_embeddings = SinusoidalPosEmb(hidden_channels)
        self.time_mlp = TimestepEmbedding(hidden_channels, hidden_channels, filter_channels)

        self.blocks = nn.ModuleList([DitWrapper(hidden_channels, out_channels, filter_channels, n_heads, kernel_size, dropout, gin_channels, hidden_channels) for _ in range(n_layers)])
        self.final_proj = nn.Conv1d(hidden_channels + out_channels, out_channels, 1)

        self.initialize_weights()

    def initialize_weights(self):
        for block in self.blocks:
            nn.init.constant_(block.block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.block.adaLN_modulation[-1].bias, 0)

    def forward(self, x, mask, mu, t, c):
        """Forward pass of the UNet1DConditional model.

        Args:
            x (torch.Tensor): shape (batch_size, in_channels, time)
            mask (_type_): shape (batch_size, 1, time)
            t (_type_): shape (batch_size)
            c (_type_): shape (batch_size, gin_channels)

        Raises:
            ValueError: _description_
            ValueError: _description_

        Returns:
            _type_: _description_
        """
        t = self.time_mlp(self.time_embeddings(t))

        x = torch.cat((x, mu), dim=1)

        for block in self.blocks:
            x = block(x, c, t, mask)

        output = self.final_proj(x * mask)

        return output * mask


class CFMDecoder(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, gin_channels):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.gin_channels = gin_channels
        self.sigma_min = 1e-4

        self.estimator = Decoder(hidden_channels, out_channels, filter_channels, p_dropout, n_layers, n_heads, kernel_size, gin_channels)

    @torch.inference_mode()
    def forward(self, mu, mask, n_timesteps, temperature=1.0, c=None):
        """Forward diffusion

        Args:
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            n_timesteps (int): number of diffusion steps
            temperature (float, optional): temperature for scaling noise. Defaults to 1.0.
            c (torch.Tensor, optional): shape: (batch_size, gin_channels)

        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        size = list(mu.size())
        size[1] = self.out_channels
        z = torch.randn(size=size).to(mu.device) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        return self.solve_euler(z, t_span=t_span, mu=mu, mask=mask, c=c)

    def solve_euler(self, x, t_span, mu, mask, c, plot_solutions=False):
        """
        Fixed euler solver for ODEs.
        Args:
            x (torch.Tensor): random noise
            t_span (torch.Tensor): n_timesteps interpolated
                shape: (n_timesteps + 1,)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            c (torch.Tensor, optional): speaker condition.
                shape: (batch_size, gin_channels)
        """
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        sol = []

        for step in range(1, len(t_span)):

            dphi_dt = self.estimator(x, mask, mu, t, c)

            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        if plot_solutions:
            pass
            # create_plot_of_all_solutions(sol)

        return sol[-1]

    def compute_loss(self, x1, mask, mu, c):
        """Computes diffusion loss

        Args:
            x1 (torch.Tensor): Target
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): target mask
                shape: (batch_size, 1, mel_timesteps)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            c (torch.Tensor, optional): speaker condition.

        Returns:
            loss: conditional flow matching loss
            y: conditional flow
                shape: (batch_size, n_feats, mel_timesteps)
        """
        b, _, t = mu.shape

        # random timestep
        t = torch.rand([b, 1, 1], device=mu.device, dtype=mu.dtype)
        # sample noise p(x_0)
        z = torch.randn_like(x1)

        y = (1 - (1 - self.sigma_min) * t) * z + t * x1
        u = x1 - (1 - self.sigma_min) * z

        loss = F.mse_loss(self.estimator(y, mask, mu, t.squeeze(), c),
                          u,
                          reduction="sum") / (torch.sum(mask) * u.shape[1])
        return loss, y


class LengthRegulator(torch.nn.Module, ABC):
    """
    Length regulator module for feed-forward Transformer.

    This is a module of length regulator described in
    `FastSpeech: Fast, Robust and Controllable Text to Speech`_.
    The length regulator expands char or
    phoneme-level embedding features to frame-level by repeating each
    feature based on the corresponding predicted durations.

    .. _`FastSpeech: Fast, Robust and Controllable Text to Speech`:
        https://arxiv.org/pdf/1905.09263.pdf

    """

    def __init__(self, pad_value=0.0):
        """
        Initialize length regulator module.

        Args:
            pad_value (float, optional): Value used for padding.
        """
        super(LengthRegulator, self).__init__()
        self.pad_value = pad_value

    def forward(self, xs, ds, alpha=1.0):
        """
        Calculate forward propagation.
        Args:
            xs (Tensor): Batch of sequences of char or phoneme embeddings (B, Tmax, D).
            ds (LongTensor): Batch of durations of each frame (B, T).
            alpha (float, optional): Alpha value to control speed of speech.
        Returns:
            Tensor: replicated input tensor based on durations (B, T*, D).
        """

        if alpha != 1.0:
            assert alpha > 0
            ds = torch.round(ds.float() * alpha).long()

        if ds.sum() == 0:
            ds[ds.sum(dim=1).eq(0)] = 1

        return pad_list([self._repeat_one_sequence(x, d) for x, d in zip(xs, ds)], self.pad_value)

    def _repeat_one_sequence(self, x, d):
        """
        Repeat each frame according to duration
        """
        return torch.repeat_interleave(x, d, dim=0)


class Swish(torch.nn.Module):
    """
    Construct a Swish activation function for Conformer.
    """

    def forward(self, x):
        """
        Return Swish activation function.
        """
        return x * torch.sigmoid(x)


class RelPositionalEncoding(torch.nn.Module):
    """
    Relative positional encoding module (new implementation).
    Details can be found in https://github.com/espnet/espnet/pull/2816.
    See : Appendix B in https://arxiv.org/abs/1901.02860
    Args:
        d_model (int): Embedding dimension.
        dropout_rate (float): Dropout rate.
        max_len (int): Maximum input length.
    """

    def __init__(self, d_model, dropout_rate, max_len=5000):
        """
        Construct an PositionalEncoding object.
        """
        super(RelPositionalEncoding, self).__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(self.d_model)
        self.dropout = torch.nn.Dropout(p=dropout_rate)
        self.pe = None
        self.extend_pe(torch.tensor(0.0).expand(1, max_len))

    def extend_pe(self, x):
        """Reset the positional encodings."""
        if self.pe is not None:
            # self.pe contains both positive and negative parts
            # the length of self.pe is 2 * input_len - 1
            if self.pe.size(1) >= x.size(1) * 2 - 1:
                if self.pe.dtype != x.dtype or self.pe.device != x.device:
                    self.pe = self.pe.to(dtype=x.dtype, device=x.device)
                return
        # Suppose `i` means to the position of query vecotr and `j` means the
        # position of key vector. We use position relative positions when keys
        # are to the left (i>j) and negative relative positions otherwise (i<j).
        pe_positive = torch.zeros(x.size(1), self.d_model, device=x.device)
        pe_negative = torch.zeros(x.size(1), self.d_model, device=x.device)
        position = torch.arange(0, x.size(1), dtype=torch.float32, device=x.device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32, device=x.device) * -(math.log(10000.0) / self.d_model))
        pe_positive[:, 0::2] = torch.sin(position * div_term)
        pe_positive[:, 1::2] = torch.cos(position * div_term)
        pe_negative[:, 0::2] = torch.sin(-1 * position * div_term)
        pe_negative[:, 1::2] = torch.cos(-1 * position * div_term)

        # Reserve the order of positive indices and concat both positive and
        # negative indices. This is used to support the shifting trick
        # as in https://arxiv.org/abs/1901.02860
        pe_positive = torch.flip(pe_positive, [0]).unsqueeze(0)
        pe_negative = pe_negative[1:].unsqueeze(0)
        pe = torch.cat([pe_positive, pe_negative], dim=1)
        self.pe = pe.to(dtype=x.dtype)

    def forward(self, x):
        """
        Add positional encoding.
        Args:
            x (torch.Tensor): Input tensor (batch, time, `*`).
        Returns:
            torch.Tensor: Encoded tensor (batch, time, `*`).
        """
        self.extend_pe(x)
        x = x * self.xscale
        pos_emb = self.pe[:, self.pe.size(1) // 2 - x.size(1) + 1: self.pe.size(1) // 2 + x.size(1), ]
        return self.dropout(x), self.dropout(pos_emb)


class MultiSequential(torch.nn.Sequential):
    """
    Multi-input multi-output torch.nn.Sequential.
    """

    def forward(self, *args):
        """
        Repeat.
        """
        for m in self:
            args = m(*args)
        return args


class MultiLayeredConv1d(torch.nn.Module):
    """
    Multi-layered conv1d for Transformer block.

    This is a module of multi-layered conv1d designed
    to replace positionwise feed-forward network
    in Transformer block, which is introduced in
    `FastSpeech: Fast, Robust and Controllable Text to Speech`_.

    .. _`FastSpeech: Fast, Robust and Controllable Text to Speech`:
        https://arxiv.org/pdf/1905.09263.pdf
    """

    def __init__(self, in_chans, hidden_chans, kernel_size, dropout_rate):
        """
        Initialize MultiLayeredConv1d module.

        Args:
            in_chans (int): Number of input channels.
            hidden_chans (int): Number of hidden channels.
            kernel_size (int): Kernel size of conv1d.
            dropout_rate (float): Dropout rate.
        """
        super(MultiLayeredConv1d, self).__init__()
        self.w_1 = torch.nn.Conv1d(in_chans, hidden_chans, kernel_size, stride=1, padding=(kernel_size - 1) // 2, )
        self.w_2 = torch.nn.Conv1d(hidden_chans, in_chans, kernel_size, stride=1, padding=(kernel_size - 1) // 2, )
        self.dropout = torch.nn.Dropout(dropout_rate)

    def forward(self, x):
        """
        Calculate forward propagation.

        Args:
            x (torch.Tensor): Batch of input tensors (B, T, in_chans).

        Returns:
            torch.Tensor: Batch of output tensors (B, T, hidden_chans).
        """
        x = torch.relu(self.w_1(x.transpose(-1, 1))).transpose(-1, 1)
        return self.w_2(self.dropout(x).transpose(-1, 1)).transpose(-1, 1)
    
    
class LayerNorm(torch.nn.LayerNorm):
    """
    Layer normalization module.

    Args:
        nout (int): Output dim size.
        dim (int): Dimension to be normalized.
    """

    def __init__(self, nout, dim=-1, eps=1e-12):
        """
        Construct an LayerNorm object.
        """
        super(LayerNorm, self).__init__(nout, eps=eps)
        self.dim = dim

    def forward(self, x):
        """
        Apply layer normalization.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Normalized tensor.
        """
        if self.dim == -1:
            return super(LayerNorm, self).forward(x)
        return super(LayerNorm, self).forward(x.transpose(1, -1)).transpose(1, -1)


class EncoderLayer(nn.Module):
    """
    Encoder layer module.

    Args:
        size (int): Input dimension.
        self_attn (torch.nn.Module): Self-attention module instance.
            `MultiHeadedAttention` or `RelPositionMultiHeadedAttention` instance
            can be used as the argument.
        feed_forward (torch.nn.Module): Feed-forward module instance.
            `PositionwiseFeedForward`, `MultiLayeredConv1d`, or `Conv1dLinear` instance
            can be used as the argument.
        feed_forward_macaron (torch.nn.Module): Additional feed-forward module instance.
            `PositionwiseFeedForward`, `MultiLayeredConv1d`, or `Conv1dLinear` instance
            can be used as the argument.
        conv_module (torch.nn.Module): Convolution module instance.
            `ConvlutionModule` instance can be used as the argument.
        dropout_rate (float): Dropout rate.
        normalize_before (bool): Whether to use layer_norm before the first block.
        concat_after (bool): Whether to concat attention layer's input and output.
            if True, additional linear will be applied.
            i.e. x -> x + linear(concat(x, att(x)))
            if False, no additional linear will be applied. i.e. x -> x + att(x)

    """

    def __init__(self, size, self_attn, feed_forward, feed_forward_macaron, conv_module, dropout_rate, normalize_before=True, concat_after=False, ):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.feed_forward_macaron = feed_forward_macaron
        self.conv_module = conv_module
        self.norm_ff = LayerNorm(size)  # for the FNN module
        self.norm_mha = LayerNorm(size)  # for the MHA module
        if feed_forward_macaron is not None:
            self.norm_ff_macaron = LayerNorm(size)
            self.ff_scale = 0.5
        else:
            self.ff_scale = 1.0
        if self.conv_module is not None:
            self.norm_conv = LayerNorm(size)  # for the CNN module
            self.norm_final = LayerNorm(size)  # for the final output of the block
        self.dropout = nn.Dropout(dropout_rate)
        self.size = size
        self.normalize_before = normalize_before
        self.concat_after = concat_after
        if self.concat_after:
            self.concat_linear = nn.Linear(size + size, size)

    def forward(self, x_input, mask, cache=None):
        """
        Compute encoded features.

        Args:
            x_input (Union[Tuple, torch.Tensor]): Input tensor w/ or w/o pos emb.
                - w/ pos emb: Tuple of tensors [(#batch, time, size), (1, time, size)].
                - w/o pos emb: Tensor (#batch, time, size).
            mask (torch.Tensor): Mask tensor for the input (#batch, time).
            cache (torch.Tensor): Cache tensor of the input (#batch, time - 1, size).

        Returns:
            torch.Tensor: Output tensor (#batch, time, size).
            torch.Tensor: Mask tensor (#batch, time).

        """
        if isinstance(x_input, tuple):
            x, pos_emb = x_input[0], x_input[1]
        else:
            x, pos_emb = x_input, None

        # whether to use macaron style
        if self.feed_forward_macaron is not None:
            residual = x
            if self.normalize_before:
                x = self.norm_ff_macaron(x)
            x = residual + self.ff_scale * self.dropout(self.feed_forward_macaron(x))
            if not self.normalize_before:
                x = self.norm_ff_macaron(x)

        # multi-headed self-attention module
        residual = x
        if self.normalize_before:
            x = self.norm_mha(x)

        if cache is None:
            x_q = x
        else:
            assert cache.shape == (x.shape[0], x.shape[1] - 1, self.size)
            x_q = x[:, -1:, :]
            residual = residual[:, -1:, :]
            mask = None if mask is None else mask[:, -1:, :]

        if pos_emb is not None:
            x_att = self.self_attn(x_q, x, x, pos_emb, mask)
        else:
            x_att = self.self_attn(x_q, x, x, mask)

        if self.concat_after:
            x_concat = torch.cat((x, x_att), dim=-1)
            x = residual + self.concat_linear(x_concat)
        else:
            x = residual + self.dropout(x_att)
        if not self.normalize_before:
            x = self.norm_mha(x)

        # convolution module
        if self.conv_module is not None:
            residual = x
            if self.normalize_before:
                x = self.norm_conv(x)
            x = residual + self.dropout(self.conv_module(x))
            if not self.normalize_before:
                x = self.norm_conv(x)

        # feed forward module
        residual = x
        if self.normalize_before:
            x = self.norm_ff(x)
        x = residual + self.ff_scale * self.dropout(self.feed_forward(x))
        if not self.normalize_before:
            x = self.norm_ff(x)

        if self.conv_module is not None:
            x = self.norm_final(x)

        if cache is not None:
            x = torch.cat([cache, x], dim=1)

        if pos_emb is not None:
            return (x, pos_emb), mask

        return x, mask


class ConvolutionModule(nn.Module):
    """
    ConvolutionModule in Conformer model.

    Args:
        channels (int): The number of channels of conv layers.
        kernel_size (int): Kernel size of conv layers.

    """

    def __init__(self, channels, kernel_size, activation=nn.ReLU(), bias=True):
        super(ConvolutionModule, self).__init__()
        # kernel_size should be an odd number for 'SAME' padding
        assert (kernel_size - 1) % 2 == 0

        self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, kernel_size=1, stride=1, padding=0, bias=bias, )
        self.depthwise_conv = nn.Conv1d(channels, channels, kernel_size, stride=1, padding=(kernel_size - 1) // 2, groups=channels, bias=bias, )
        self.norm = nn.SyncBatchNorm.convert_sync_batchnorm(nn.BatchNorm1d(channels))
        self.pointwise_conv2 = nn.Conv1d(channels, channels, kernel_size=1, stride=1, padding=0, bias=bias, )
        self.activation = activation

    def forward(self, x):
        """
        Compute convolution module.

        Args:
            x (torch.Tensor): Input tensor (#batch, time, channels).

        Returns:
            torch.Tensor: Output tensor (#batch, time, channels).

        """
        # exchange the temporal dimension and the feature dimension
        x = x.transpose(1, 2)

        # GLU mechanism
        x = self.pointwise_conv1(x)  # (batch, 2*channel, dim)
        x = nn.functional.glu(x, dim=1)  # (batch, channel, dim)

        # 1D Depthwise Conv
        x = self.depthwise_conv(x)
        x = self.activation(self.norm(x))

        x = self.pointwise_conv2(x)

        return x.transpose(1, 2)


class ConditionalLayerNorm(nn.Module):
    def __init__(self,
                 hidden_dim,
                 speaker_embedding_dim,
                 dim=-1):
        super(ConditionalLayerNorm, self).__init__()
        self.dim = dim
        if isinstance(hidden_dim, int):
            self.normal_shape = hidden_dim
        self.speaker_embedding_dim = speaker_embedding_dim
        self.W_scale = nn.Sequential(nn.Linear(self.speaker_embedding_dim, self.normal_shape),
                                     nn.Tanh(),
                                     nn.Linear(self.normal_shape, self.normal_shape))
        self.W_bias = nn.Sequential(nn.Linear(self.speaker_embedding_dim, self.normal_shape),
                                    nn.Tanh(),
                                    nn.Linear(self.normal_shape, self.normal_shape))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.constant_(self.W_scale[0].weight, 0.0)
        torch.nn.init.constant_(self.W_scale[2].weight, 0.0)
        torch.nn.init.constant_(self.W_scale[0].bias, 1.0)
        torch.nn.init.constant_(self.W_scale[2].bias, 1.0)
        torch.nn.init.constant_(self.W_bias[0].weight, 0.0)
        torch.nn.init.constant_(self.W_bias[2].weight, 0.0)
        torch.nn.init.constant_(self.W_bias[0].bias, 0.0)
        torch.nn.init.constant_(self.W_bias[2].bias, 0.0)

    def forward(self, x, speaker_embedding):

        if self.dim != -1:
            x = x.transpose(-1, self.dim)

        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        scale = self.W_scale(speaker_embedding)
        bias = self.W_bias(speaker_embedding)

        y = scale.unsqueeze(1) * ((x - mean) / var) + bias.unsqueeze(1)

        if self.dim != -1:
            y = y.transpose(-1, self.dim)

        return y


class AdaIN1d(nn.Module):
    """
    MIT Licensed

    Copyright (c) 2022 Aaron (Yinghao) Li
    https://github.com/yl4579/StyleTTS/blob/main/models.py
    """

    def __init__(self, style_dim, num_features):
        super().__init__()
        self.norm = nn.InstanceNorm1d(num_features, affine=False)
        self.fc = nn.Linear(style_dim, num_features * 2)

    def forward(self, x, s):
        h = self.fc(s)
        h = h.view(h.size(0), h.size(1), 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        return (1 + gamma.transpose(1, 2)) * self.norm(x.transpose(1, 2)).transpose(1, 2) + beta.transpose(1, 2)


class MultiHeadedAttention(nn.Module):
    """
    Multi-Head Attention layer.

    Args:
        n_head (int): The number of heads.
        n_feat (int): The number of features.
        dropout_rate (float): Dropout rate.
    """

    def __init__(self, n_head, n_feat, dropout_rate):
        """
        Construct an MultiHeadedAttention object.
        """
        super(MultiHeadedAttention, self).__init__()
        assert n_feat % n_head == 0
        # We assume d_v always equals d_k
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward_qkv(self, query, key, value):
        """
        Transform query, key and value.

        Args:
            query (torch.Tensor): Query tensor (#batch, time1, size).
            key (torch.Tensor): Key tensor (#batch, time2, size).
            value (torch.Tensor): Value tensor (#batch, time2, size).

        Returns:
            torch.Tensor: Transformed query tensor (#batch, n_head, time1, d_k).
            torch.Tensor: Transformed key tensor (#batch, n_head, time2, d_k).
            torch.Tensor: Transformed value tensor (#batch, n_head, time2, d_k).
        """
        n_batch = query.size(0)
        q = self.linear_q(query).view(n_batch, -1, self.h, self.d_k)
        k = self.linear_k(key).view(n_batch, -1, self.h, self.d_k)
        v = self.linear_v(value).view(n_batch, -1, self.h, self.d_k)
        q = q.transpose(1, 2)  # (batch, head, time1, d_k)
        k = k.transpose(1, 2)  # (batch, head, time2, d_k)
        v = v.transpose(1, 2)  # (batch, head, time2, d_k)

        return q, k, v

    def forward_attention(self, value, scores, mask):
        """
        Compute attention context vector.

        Args:
            value (torch.Tensor): Transformed value (#batch, n_head, time2, d_k).
            scores (torch.Tensor): Attention score (#batch, n_head, time1, time2).
            mask (torch.Tensor): Mask (#batch, 1, time2) or (#batch, time1, time2).

        Returns:
            torch.Tensor: Transformed value (#batch, time1, d_model)
                weighted by the attention score (#batch, time1, time2).
        """
        n_batch = value.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1).eq(0)  # (batch, 1, *, time2)
            min_value = float(numpy.finfo(torch.tensor(0, dtype=scores.dtype).numpy().dtype).min)
            scores = scores.masked_fill(mask, min_value)
            self.attn = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)  # (batch, head, time1, time2)
        else:
            self.attn = torch.softmax(scores, dim=-1)  # (batch, head, time1, time2)

        p_attn = self.dropout(self.attn)
        x = torch.matmul(p_attn, value)  # (batch, head, time1, d_k)
        x = (x.transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k))  # (batch, time1, d_model)

        return self.linear_out(x)  # (batch, time1, d_model)

    def forward(self, query, key, value, mask):
        """
        Compute scaled dot product attention.

        Args:
            query (torch.Tensor): Query tensor (#batch, time1, size).
            key (torch.Tensor): Key tensor (#batch, time2, size).
            value (torch.Tensor): Value tensor (#batch, time2, size).
            mask (torch.Tensor): Mask tensor (#batch, 1, time2) or
                (#batch, time1, time2).

        Returns:
            torch.Tensor: Output tensor (#batch, time1, d_model).
        """
        q, k, v = self.forward_qkv(query, key, value)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.forward_attention(v, scores, mask)


class RelPositionMultiHeadedAttention(MultiHeadedAttention):
    """
    Multi-Head Attention layer with relative position encoding.
    Details can be found in https://github.com/espnet/espnet/pull/2816.
    Paper: https://arxiv.org/abs/1901.02860
    Args:
        n_head (int): The number of heads.
        n_feat (int): The number of features.
        dropout_rate (float): Dropout rate.
        zero_triu (bool): Whether to zero the upper triangular part of attention matrix.
    """

    def __init__(self, n_head, n_feat, dropout_rate, zero_triu=False):
        """Construct an RelPositionMultiHeadedAttention object."""
        super().__init__(n_head, n_feat, dropout_rate)
        self.zero_triu = zero_triu
        # linear transformation for positional encoding
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        # these two learnable bias are used in matrix c and matrix d
        # as described in https://arxiv.org/abs/1901.02860 Section 3.3
        self.pos_bias_u = nn.Parameter(torch.Tensor(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.Tensor(self.h, self.d_k))
        torch.nn.init.xavier_uniform_(self.pos_bias_u)
        torch.nn.init.xavier_uniform_(self.pos_bias_v)

    def rel_shift(self, x):
        """
        Compute relative positional encoding.
        Args:
            x (torch.Tensor): Input tensor (batch, head, time1, 2*time1-1).
            time1 means the length of query vector.
        Returns:
            torch.Tensor: Output tensor.
        """
        zero_pad = torch.zeros((*x.size()[:3], 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)

        x_padded = x_padded.view(*x.size()[:2], x.size(3) + 1, x.size(2))
        x = x_padded[:, :, 1:].view_as(x)[:, :, :, : x.size(-1) // 2 + 1]  # only keep the positions from 0 to time2

        if self.zero_triu:
            ones = torch.ones((x.size(2), x.size(3)), device=x.device)
            x = x * torch.tril(ones, x.size(3) - x.size(2))[None, None, :, :]

        return x

    def forward(self, query, key, value, pos_emb, mask):
        """
        Compute 'Scaled Dot Product Attention' with rel. positional encoding.
        Args:
            query (torch.Tensor): Query tensor (#batch, time1, size).
            key (torch.Tensor): Key tensor (#batch, time2, size).
            value (torch.Tensor): Value tensor (#batch, time2, size).
            pos_emb (torch.Tensor): Positional embedding tensor
                (#batch, 2*time1-1, size).
            mask (torch.Tensor): Mask tensor (#batch, 1, time2) or
                (#batch, time1, time2).
        Returns:
            torch.Tensor: Output tensor (#batch, time1, d_model).
        """
        q, k, v = self.forward_qkv(query, key, value)
        q = q.transpose(1, 2)  # (batch, time1, head, d_k)

        n_batch_pos = pos_emb.size(0)
        p = self.linear_pos(pos_emb).view(n_batch_pos, -1, self.h, self.d_k)
        p = p.transpose(1, 2)  # (batch, head, 2*time1-1, d_k)

        # (batch, head, time1, d_k)
        q_with_bias_u = (q + self.pos_bias_u).transpose(1, 2)
        # (batch, head, time1, d_k)
        q_with_bias_v = (q + self.pos_bias_v).transpose(1, 2)

        # compute attention score
        # first compute matrix a and matrix c
        # as described in https://arxiv.org/abs/1901.02860 Section 3.3
        # (batch, head, time1, time2)
        matrix_ac = torch.matmul(q_with_bias_u, k.transpose(-2, -1))

        # compute matrix b and matrix d
        # (batch, head, time1, 2*time1-1)
        matrix_bd = torch.matmul(q_with_bias_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)

        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)  # (batch, head, time1, time2)

        return self.forward_attention(v, scores, mask)


class Conformer(torch.nn.Module):
    """
    Conformer encoder module.

    Args:
        idim (int): Input dimension.
        attention_dim (int): Dimension of attention.
        attention_heads (int): The number of heads of multi head attention.
        linear_units (int): The number of units of position-wise feed forward.
        num_blocks (int): The number of decoder blocks.
        dropout_rate (float): Dropout rate.
        positional_dropout_rate (float): Dropout rate after adding positional encoding.
        attention_dropout_rate (float): Dropout rate in attention.
        input_layer (Union[str, torch.nn.Module]): Input layer type.
        normalize_before (bool): Whether to use layer_norm before the first block.
        concat_after (bool): Whether to concat attention layer's input and output.
            if True, additional linear will be applied.
            i.e. x -> x + linear(concat(x, att(x)))
            if False, no additional linear will be applied. i.e. x -> x + att(x)
        positionwise_conv_kernel_size (int): Kernel size of positionwise conv1d layer.
        macaron_style (bool): Whether to use macaron style for positionwise layer.
        use_cnn_module (bool): Whether to use convolution module.
        cnn_module_kernel (int): Kernel size of convolution module.

    """

    def __init__(self, conformer_type, attention_dim=256, attention_heads=4, linear_units=2048, num_blocks=6, dropout_rate=0.1, positional_dropout_rate=0.1,
                 attention_dropout_rate=0.0, input_layer="conv2d", normalize_before=True, concat_after=False, positionwise_conv_kernel_size=1,
                 macaron_style=False, use_cnn_module=False, cnn_module_kernel=31, zero_triu=False, utt_embed=None, lang_embs=None, lang_emb_size=16, use_output_norm=True, embedding_integration="AdaIN"):
        super(Conformer, self).__init__()

        activation = Swish()
        self.conv_subsampling_factor = 1
        self.use_output_norm = use_output_norm

        if isinstance(input_layer, torch.nn.Module):
            self.embed = input_layer
            self.art_embed_norm = LayerNorm(attention_dim)
            self.pos_enc = RelPositionalEncoding(attention_dim, positional_dropout_rate)
        elif input_layer is None:
            self.embed = None
            self.pos_enc = torch.nn.Sequential(RelPositionalEncoding(attention_dim, positional_dropout_rate))
        else:
            raise ValueError("unknown input_layer: " + input_layer)

        if self.use_output_norm:
            self.output_norm = LayerNorm(attention_dim)
        self.utt_embed = utt_embed
        self.conformer_type = conformer_type
        self.use_conditional_layernorm_embedding_integration = embedding_integration in ["AdaIN", "ConditionalLayerNorm"]
        if utt_embed is not None:
            if conformer_type == "encoder":  # the encoder gets an additional conditioning signal added to its output
                if embedding_integration == "AdaIN":
                    self.encoder_embedding_projection = AdaIN1d(style_dim=utt_embed, num_features=attention_dim)
                elif embedding_integration == "ConditionalLayerNorm":
                    self.encoder_embedding_projection = ConditionalLayerNorm(speaker_embedding_dim=utt_embed, hidden_dim=attention_dim)
                else:
                    self.encoder_embedding_projection = torch.nn.Linear(attention_dim + utt_embed, attention_dim)
            else:
                if embedding_integration == "AdaIN":
                    self.decoder_embedding_projections = repeat(num_blocks, lambda lnum: AdaIN1d(style_dim=utt_embed, num_features=attention_dim))
                elif embedding_integration == "ConditionalLayerNorm":
                    self.decoder_embedding_projections = repeat(num_blocks, lambda lnum: ConditionalLayerNorm(speaker_embedding_dim=utt_embed, hidden_dim=attention_dim))
                else:
                    self.decoder_embedding_projections = repeat(num_blocks, lambda lnum: torch.nn.Linear(attention_dim + utt_embed, attention_dim))
        if lang_embs is not None:
            self.language_embedding = torch.nn.Embedding(num_embeddings=lang_embs, embedding_dim=lang_emb_size)
            if lang_emb_size == attention_dim:
                self.language_embedding_projection = lambda x: x
            else:
                self.language_embedding_projection = torch.nn.Linear(lang_emb_size, attention_dim)
            self.language_emb_norm = LayerNorm(attention_dim)

        # self-attention module definition
        encoder_selfattn_layer = RelPositionMultiHeadedAttention
        encoder_selfattn_layer_args = (attention_heads, attention_dim, attention_dropout_rate, zero_triu)

        # feed-forward module definition
        positionwise_layer = MultiLayeredConv1d
        positionwise_layer_args = (attention_dim, linear_units, positionwise_conv_kernel_size, dropout_rate,)

        # convolution module definition
        convolution_layer = ConvolutionModule
        convolution_layer_args = (attention_dim, cnn_module_kernel, activation)

        self.encoders = repeat(num_blocks, lambda lnum: EncoderLayer(attention_dim, encoder_selfattn_layer(*encoder_selfattn_layer_args),
                                                                     positionwise_layer(*positionwise_layer_args),
                                                                     positionwise_layer(*positionwise_layer_args) if macaron_style else None,
                                                                     convolution_layer(*convolution_layer_args) if use_cnn_module else None, dropout_rate,
                                                                     normalize_before, concat_after))

    def forward(self,
                xs,
                masks,
                utterance_embedding=None,
                lang_ids=None):
        """
        Encode input sequence.
        Args:
            utterance_embedding: embedding containing lots of conditioning signals
            lang_ids: ids of the languages per sample in the batch
            xs (torch.Tensor): Input tensor (#batch, time, idim).
            masks (torch.Tensor): Mask tensor (#batch, time).
        Returns:
            torch.Tensor: Output tensor (#batch, time, attention_dim).
            torch.Tensor: Mask tensor (#batch, time).
        """

        if self.embed is not None:
            xs = self.embed(xs)
            xs = self.art_embed_norm(xs)

        if lang_ids is not None:
            lang_embs = self.language_embedding(lang_ids)
            projected_lang_embs = self.language_embedding_projection(lang_embs).unsqueeze(-1).transpose(1, 2)
            projected_lang_embs = self.language_emb_norm(projected_lang_embs)
            xs = xs + projected_lang_embs  # offset phoneme representation by language specific offset

        xs = self.pos_enc(xs)

        for encoder_index, encoder in enumerate(self.encoders):
            if self.utt_embed:
                if isinstance(xs, tuple):
                    x, pos_emb = xs[0], xs[1]
                    if self.conformer_type != "encoder":
                        x = integrate_with_utt_embed(hs=x,
                                                     utt_embeddings=utterance_embedding,
                                                     projection=self.decoder_embedding_projections[encoder_index],
                                                     embedding_training=self.use_conditional_layernorm_embedding_integration)
                    xs = (x, pos_emb)
                else:
                    if self.conformer_type != "encoder":
                        xs = integrate_with_utt_embed(hs=xs,
                                                      utt_embeddings=utterance_embedding,
                                                      projection=self.decoder_embedding_projections[encoder_index],
                                                      embedding_training=self.use_conditional_layernorm_embedding_integration)
            xs, masks = encoder(xs, masks)

        if isinstance(xs, tuple):
            xs = xs[0]

        if self.utt_embed and self.conformer_type == "encoder":
            xs = integrate_with_utt_embed(hs=xs,
                                          utt_embeddings=utterance_embedding,
                                          projection=self.encoder_embedding_projection,
                                          embedding_training=self.use_conditional_layernorm_embedding_integration)
        elif self.use_output_norm:
            xs = self.output_norm(xs)

        return xs, masks


class ToucanTTS(torch.nn.Module):

    def __init__(self,
                 weights,
                 config):
        super().__init__()

        self.config = config
        config = dotwiz.DotWiz(config)

        input_feature_dimensions = config.input_feature_dimensions
        attention_dimension = config.attention_dimension
        attention_heads = config.attention_heads
        positionwise_conv_kernel_size = config.positionwise_conv_kernel_size
        use_scaled_positional_encoding = config.use_scaled_positional_encoding
        use_macaron_style_in_conformer = config.use_macaron_style_in_conformer
        use_cnn_in_conformer = config.use_cnn_in_conformer
        encoder_layers = config.encoder_layers
        encoder_units = config.encoder_units
        encoder_normalize_before = config.encoder_normalize_before
        encoder_concat_after = config.encoder_concat_after
        conformer_encoder_kernel_size = config.conformer_encoder_kernel_size
        transformer_enc_dropout_rate = config.transformer_enc_dropout_rate
        transformer_enc_positional_dropout_rate = config.transformer_enc_positional_dropout_rate
        transformer_enc_attn_dropout_rate = config.transformer_enc_attn_dropout_rate
        decoder_layers = config.decoder_layers
        decoder_units = config.decoder_units
        decoder_concat_after = config.decoder_concat_after
        conformer_decoder_kernel_size = config.conformer_decoder_kernel_size
        decoder_normalize_before = config.decoder_normalize_before
        transformer_dec_dropout_rate = config.transformer_dec_dropout_rate
        transformer_dec_positional_dropout_rate = config.transformer_dec_positional_dropout_rate
        transformer_dec_attn_dropout_rate = config.transformer_dec_attn_dropout_rate
        duration_predictor_layers = config.duration_predictor_layers
        duration_predictor_kernel_size = config.duration_predictor_kernel_size
        duration_predictor_dropout_rate = config.duration_predictor_dropout_rate
        pitch_predictor_layers = config.pitch_predictor_layers
        pitch_predictor_kernel_size = config.pitch_predictor_kernel_size
        pitch_predictor_dropout = config.pitch_predictor_dropout
        pitch_embed_kernel_size = config.pitch_embed_kernel_size
        pitch_embed_dropout = config.pitch_embed_dropout
        energy_predictor_layers = config.energy_predictor_layers
        energy_predictor_kernel_size = config.energy_predictor_kernel_size
        energy_predictor_dropout = config.energy_predictor_dropout
        energy_embed_kernel_size = config.energy_embed_kernel_size
        energy_embed_dropout = config.energy_embed_dropout
        cfm_filter_channels = config.cfm_filter_channels
        cfm_heads = config.cfm_heads
        cfm_layers = config.cfm_layers
        cfm_kernel_size = config.cfm_kernel_size
        cfm_p_dropout = config.cfm_p_dropout
        utt_embed_dim = config.utt_embed_dim
        lang_embs = config.lang_embs
        spec_channels = config.spec_channels
        embedding_integration = config.embedding_integration
        lang_emb_size = config.lang_emb_size
        integrate_language_embedding_into_encoder_out = config.integrate_language_embedding_into_encoder_out
        prosody_channels = config.prosody_channels

        if lang_embs is None or lang_embs == 0:
            lang_embs = None
            integrate_language_embedding_into_encoder_out = False
        if integrate_language_embedding_into_encoder_out:
            utt_embed_dim = utt_embed_dim + lang_emb_size

        self.input_feature_dimensions = input_feature_dimensions
        self.attention_dimension = attention_dimension
        self.use_scaled_pos_enc = use_scaled_positional_encoding
        self.multilingual_model = lang_embs is not None
        self.multispeaker_model = utt_embed_dim is not None
        self.integrate_language_embedding_into_encoder_out = integrate_language_embedding_into_encoder_out
        self.use_conditional_layernorm_embedding_integration = embedding_integration in ["AdaIN", "ConditionalLayerNorm"]

        articulatory_feature_embedding = Sequential(Linear(input_feature_dimensions, 100), Tanh(), Linear(100, attention_dimension))
        self.encoder = Conformer(conformer_type="encoder",
                                 attention_dim=attention_dimension,
                                 attention_heads=attention_heads,
                                 linear_units=encoder_units,
                                 num_blocks=encoder_layers,
                                 input_layer=articulatory_feature_embedding,
                                 dropout_rate=transformer_enc_dropout_rate,
                                 positional_dropout_rate=transformer_enc_positional_dropout_rate,
                                 attention_dropout_rate=transformer_enc_attn_dropout_rate,
                                 normalize_before=encoder_normalize_before,
                                 concat_after=encoder_concat_after,
                                 positionwise_conv_kernel_size=positionwise_conv_kernel_size,
                                 macaron_style=use_macaron_style_in_conformer,
                                 use_cnn_module=True,
                                 cnn_module_kernel=conformer_encoder_kernel_size,
                                 zero_triu=False,
                                 utt_embed=utt_embed_dim,
                                 lang_embs=lang_embs,
                                 lang_emb_size=lang_emb_size,
                                 use_output_norm=True,
                                 embedding_integration=embedding_integration)

        self.duration_predictor = CFMDecoder(hidden_channels=prosody_channels,
                                             out_channels=1,
                                             filter_channels=prosody_channels,
                                             n_heads=1,
                                             n_layers=duration_predictor_layers,
                                             kernel_size=duration_predictor_kernel_size,
                                             p_dropout=duration_predictor_dropout_rate,
                                             gin_channels=utt_embed_dim)

        self.pitch_predictor = CFMDecoder(hidden_channels=prosody_channels,
                                          out_channels=1,
                                          filter_channels=prosody_channels,
                                          n_heads=1,
                                          n_layers=pitch_predictor_layers,
                                          kernel_size=pitch_predictor_kernel_size,
                                          p_dropout=pitch_predictor_dropout,
                                          gin_channels=utt_embed_dim)

        self.energy_predictor = CFMDecoder(hidden_channels=prosody_channels,
                                           out_channels=1,
                                           filter_channels=prosody_channels,
                                           n_heads=1,
                                           n_layers=energy_predictor_layers,
                                           kernel_size=energy_predictor_kernel_size,
                                           p_dropout=energy_predictor_dropout,
                                           gin_channels=utt_embed_dim)

        self.pitch_embed = Sequential(torch.nn.Conv1d(in_channels=1,
                                                      out_channels=attention_dimension,
                                                      kernel_size=pitch_embed_kernel_size,
                                                      padding=(pitch_embed_kernel_size - 1) // 2),
                                      torch.nn.Dropout(pitch_embed_dropout))

        self.energy_embed = Sequential(torch.nn.Conv1d(in_channels=1,
                                                       out_channels=attention_dimension,
                                                       kernel_size=energy_embed_kernel_size,
                                                       padding=(energy_embed_kernel_size - 1) // 2),
                                       torch.nn.Dropout(energy_embed_dropout))

        self.length_regulator = LengthRegulator()

        self.decoder = Conformer(conformer_type="decoder",
                                 attention_dim=attention_dimension,
                                 attention_heads=attention_heads,
                                 linear_units=decoder_units,
                                 num_blocks=decoder_layers,
                                 input_layer=None,
                                 dropout_rate=transformer_dec_dropout_rate,
                                 positional_dropout_rate=transformer_dec_positional_dropout_rate,
                                 attention_dropout_rate=transformer_dec_attn_dropout_rate,
                                 normalize_before=decoder_normalize_before,
                                 concat_after=decoder_concat_after,
                                 positionwise_conv_kernel_size=positionwise_conv_kernel_size,
                                 macaron_style=use_macaron_style_in_conformer,
                                 use_cnn_module=use_cnn_in_conformer,
                                 cnn_module_kernel=conformer_decoder_kernel_size,
                                 use_output_norm=not embedding_integration in ["AdaIN", "ConditionalLayerNorm"],
                                 utt_embed=utt_embed_dim,
                                 embedding_integration=embedding_integration)

        self.output_projection = torch.nn.Linear(attention_dimension, spec_channels)
        self.pitch_latent_reduction = torch.nn.Linear(attention_dimension, prosody_channels)
        self.energy_latent_reduction = torch.nn.Linear(attention_dimension, prosody_channels)
        self.duration_latent_reduction = torch.nn.Linear(attention_dimension, prosody_channels)

        self.flow_matching_decoder = CFMDecoder(hidden_channels=spec_channels,
                                                out_channels=spec_channels,
                                                filter_channels=cfm_filter_channels,
                                                n_heads=cfm_heads,
                                                n_layers=cfm_layers,
                                                kernel_size=cfm_kernel_size,
                                                p_dropout=cfm_p_dropout,
                                                gin_channels=utt_embed_dim)
        self.load_state_dict(weights)
        self.eval()

    def _forward(self,
                 text_tensors,
                 text_lengths,
                 gold_durations=None,
                 gold_pitch=None,
                 gold_energy=None,
                 duration_scaling_factor=1.0,
                 utterance_embedding=None,
                 lang_ids=None,
                 pitch_variance_scale=1.0,
                 energy_variance_scale=1.0,
                 pause_duration_scaling_factor=1.0,
                 prosody_creativity=0.1):

        text_tensors = torch.clamp(text_tensors, max=1.0)
        # this is necessary, because of the way we represent modifiers to keep them identifiable.

        if not self.multilingual_model:
            lang_ids = None

        if not self.multispeaker_model:
            utterance_embedding = None

        if utterance_embedding is not None:
            utterance_embedding = torch.nn.functional.normalize(utterance_embedding)
            if self.integrate_language_embedding_into_encoder_out and lang_ids is not None:
                lang_embs = self.encoder.language_embedding(lang_ids)
                lang_embs = torch.nn.functional.normalize(lang_embs)
                utterance_embedding = torch.cat([lang_embs, utterance_embedding], dim=1).detach()

        # encoding the texts
        text_masks = make_non_pad_mask(text_lengths, device=text_lengths.device).unsqueeze(-2)
        encoded_texts, _ = self.encoder(text_tensors, text_masks, utterance_embedding=utterance_embedding, lang_ids=lang_ids)

        # predicting pitch, energy and durations
        reduced_pitch_space = F.dropout(self.pitch_latent_reduction(encoded_texts), p=0.1).transpose(1, 2)
        pitch_predictions = self.pitch_predictor(mu=reduced_pitch_space,
                                                 mask=text_masks.float(),
                                                 n_timesteps=20,
                                                 temperature=prosody_creativity,
                                                 c=utterance_embedding) if gold_pitch is None else gold_pitch
        pitch_predictions = _scale_variance(pitch_predictions, pitch_variance_scale)
        embedded_pitch_curve = self.pitch_embed(pitch_predictions).transpose(1, 2)

        reduced_energy_space = F.dropout(self.energy_latent_reduction(encoded_texts + embedded_pitch_curve), p=0.1).transpose(1, 2)
        energy_predictions = self.energy_predictor(mu=reduced_energy_space,
                                                   mask=text_masks.float(),
                                                   n_timesteps=20,
                                                   temperature=prosody_creativity,
                                                   c=utterance_embedding) if gold_energy is None else gold_energy
        energy_predictions = _scale_variance(energy_predictions, energy_variance_scale)
        embedded_energy_curve = self.energy_embed(energy_predictions).transpose(1, 2)

        reduced_duration_space = F.dropout(self.duration_latent_reduction(encoded_texts + embedded_pitch_curve + embedded_energy_curve), p=0.1).transpose(1, 2)
        predicted_durations = torch.clamp(torch.ceil(self.duration_predictor(mu=reduced_duration_space,
                                                                             mask=text_masks.float(),
                                                                             n_timesteps=20,
                                                                             temperature=prosody_creativity,
                                                                             c=utterance_embedding)), min=0.0).long().squeeze(1) if gold_durations is None else gold_durations.squeeze(1)

        # modifying the predictions with control parameters
        for phoneme_index, phoneme_vector in enumerate(text_tensors.squeeze(0)):
            if phoneme_vector[get_feature_to_index_lookup()["word-boundary"]] == 1:
                predicted_durations[0][phoneme_index] = 0
            if phoneme_vector[get_feature_to_index_lookup()["silence"]] == 1 and pause_duration_scaling_factor != 1.0:
                predicted_durations[0][phoneme_index] = torch.round(predicted_durations[0][phoneme_index].float() * pause_duration_scaling_factor).long()
        if duration_scaling_factor != 1.0:
            assert duration_scaling_factor > 0.0
            predicted_durations = torch.round(predicted_durations.float() * duration_scaling_factor).long()

        # enriching the text with pitch and energy info
        enriched_encoded_texts = encoded_texts + embedded_pitch_curve + embedded_energy_curve

        # predicting durations for text and upsampling accordingly
        upsampled_enriched_encoded_texts = self.length_regulator(enriched_encoded_texts, predicted_durations)

        # decoding spectrogram
        decoded_speech, _ = self.decoder(upsampled_enriched_encoded_texts, None, utterance_embedding=utterance_embedding)

        preliminary_spectrogram = self.output_projection(decoded_speech)

        refined_codec_frames = self.flow_matching_decoder(mu=preliminary_spectrogram.transpose(1, 2),
                                                          mask=make_non_pad_mask([len(decoded_speech[0])], device=decoded_speech.device).unsqueeze(-2),
                                                          n_timesteps=25,
                                                          temperature=0.1,  # low temperature, so the model follows the specified prosody curves better.
                                                          c=None).transpose(1, 2)

        return refined_codec_frames, predicted_durations.squeeze(), pitch_predictions.squeeze(), energy_predictions.squeeze()

    @torch.inference_mode()
    def forward(self,
                text,
                durations=None,
                pitch=None,
                energy=None,
                utterance_embedding=None,
                return_duration_pitch_energy=False,
                lang_id=None,
                duration_scaling_factor=1.0,
                pitch_variance_scale=1.0,
                energy_variance_scale=1.0,
                pause_duration_scaling_factor=1.0,
                prosody_creativity=0.1):
        """
        Generate the sequence of spectrogram frames given the sequence of vectorized phonemes.

        Args:
            text: input sequence of vectorized phonemes
            durations: durations to be used (optional, if not provided, they will be predicted)
            pitch: token-averaged pitch curve to be used (optional, if not provided, it will be predicted)
            energy: token-averaged energy curve to be used (optional, if not provided, it will be predicted)
            return_duration_pitch_energy: whether to return the list of predicted durations for nicer plotting
            utterance_embedding: embedding of speaker information
            lang_id: id to be fed into the embedding layer that contains language information
            duration_scaling_factor: reasonable values are 0.8 < scale < 1.2.
                                     1.0 means no scaling happens, higher values increase durations for the whole
                                     utterance, lower values decrease durations for the whole utterance.
            pitch_variance_scale: reasonable values are 0.6 < scale < 1.4.
                                  1.0 means no scaling happens, higher values increase variance of the pitch curve,
                                  lower values decrease variance of the pitch curve.
            energy_variance_scale: reasonable values are 0.6 < scale < 1.4.
                                   1.0 means no scaling happens, higher values increase variance of the energy curve,
                                   lower values decrease variance of the energy curve.
            pause_duration_scaling_factor: reasonable values are 0.6 < scale < 1.4.
                                   scales the durations of pauses on top of the regular duration scaling

        Returns:
            features spectrogram

        """
        # setup batch axis
        text_length = torch.tensor([text.shape[0]], dtype=torch.long, device=text.device)
        if durations is not None:
            durations = durations.unsqueeze(0).to(text.device)
        if pitch is not None:
            pitch = pitch.unsqueeze(0).to(text.device)
        if energy is not None:
            energy = energy.unsqueeze(0).to(text.device)
        if lang_id is not None:
            lang_id = lang_id.to(text.device)

        outs, \
        predicted_durations, \
        pitch_predictions, \
        energy_predictions = self._forward(text.unsqueeze(0),
                                           text_length,
                                           gold_durations=durations,
                                           gold_pitch=pitch,
                                           gold_energy=energy,
                                           utterance_embedding=utterance_embedding.unsqueeze(0) if utterance_embedding is not None else None, lang_ids=lang_id,
                                           duration_scaling_factor=duration_scaling_factor,
                                           pitch_variance_scale=pitch_variance_scale,
                                           energy_variance_scale=energy_variance_scale,
                                           pause_duration_scaling_factor=pause_duration_scaling_factor,
                                           prosody_creativity=prosody_creativity)

        if return_duration_pitch_energy:
            return outs.squeeze().transpose(0, 1), predicted_durations, pitch_predictions, energy_predictions
        return outs.squeeze().transpose(0, 1)

    def store_inverse_all(self):
        def remove_weight_norm(m):
            try:
                torch.nn.utils.remove_weight_norm(m)
            except ValueError:  # this module didn't have weight norm
                return

        # self.post_flow.store_inverse()  # we're no longer using glow, so this is deprecated
        self.apply(remove_weight_norm)


class HiFiGANResidualBlock(torch.nn.Module):
    """Residual block module in HiFiGAN."""

    def __init__(self,
                 kernel_size=3,
                 channels=512,
                 dilations=(1, 3, 5),
                 bias=True,
                 use_additional_convs=True,
                 nonlinear_activation="LeakyReLU",
                 nonlinear_activation_params={"negative_slope": 0.1}, ):
        """
        Initialize HiFiGANResidualBlock module.

        Args:
            kernel_size (int): Kernel size of dilation convolution layer.
            channels (int): Number of channels for convolution layer.
            dilations (List[int]): List of dilation factors.
            use_additional_convs (bool): Whether to use additional convolution layers.
            bias (bool): Whether to add bias parameter in convolution layers.
            nonlinear_activation (str): Activation function module name.
            nonlinear_activation_params (dict): Hyperparameters for activation function.
        """
        super().__init__()
        self.use_additional_convs = use_additional_convs
        self.convs1 = torch.nn.ModuleList()
        if use_additional_convs:
            self.convs2 = torch.nn.ModuleList()
        assert kernel_size % 2 == 1, "Kernel size must be odd number."
        for dilation in dilations:
            self.convs1 += [torch.nn.Sequential(getattr(torch.nn, nonlinear_activation)(**nonlinear_activation_params),
                                                torch.nn.Conv1d(channels,
                                                                channels,
                                                                kernel_size,
                                                                1,
                                                                dilation=dilation,
                                                                bias=bias,
                                                                padding=(kernel_size - 1) // 2 * dilation, ), )]
            if use_additional_convs:
                self.convs2 += [torch.nn.Sequential(getattr(torch.nn, nonlinear_activation)(**nonlinear_activation_params),
                                                    torch.nn.Conv1d(channels,
                                                                    channels,
                                                                    kernel_size,
                                                                    1,
                                                                    dilation=1,
                                                                    bias=bias,
                                                                    padding=(kernel_size - 1) // 2, ), )]

    def forward(self, x):
        """
        Calculate forward propagation.

        Args:
            x (Tensor): Input tensor (B, channels, T).

        Returns:
            Tensor: Output tensor (B, channels, T).
        """
        for idx in range(len(self.convs1)):
            xt = self.convs1[idx](x)
            if self.use_additional_convs:
                xt = self.convs2[idx](xt)
            x = xt + x
        return x


class HiFiGAN(torch.nn.Module):
    def __init__(self,
                 in_channels=128,
                 out_channels=1,
                 channels=768,
                 kernel_size=7,
                 upsample_scales=(8, 6, 2, 2, 2),  # CAREFUL: Avocodo assumes that there are always 4 upsample scales, because it takes intermediate results.
                 upsample_kernel_sizes=(16, 12, 4, 4, 4),
                 resblock_kernel_sizes=(3, 7, 11),
                 resblock_dilations=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                 use_additional_convs=True,
                 bias=True,
                 nonlinear_activation="LeakyReLU",
                 nonlinear_activation_params={"negative_slope": 0.1},
                 weights=None):
        """
        Initialize HiFiGANGenerator module.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            channels (int): Number of hidden representation channels.
            kernel_size (int): Kernel size of initial and final conv layer.
            upsample_scales (list): List of upsampling scales.
            upsample_kernel_sizes (list): List of kernel sizes for upsampling layers.
            resblock_kernel_sizes (list): List of kernel sizes for residual blocks.
            resblock_dilations (list): List of dilation list for residual blocks.
            use_additional_convs (bool): Whether to use additional conv layers in residual blocks.
            bias (bool): Whether to add bias parameter in convolution layers.
            nonlinear_activation (str): Activation function module name.
            nonlinear_activation_params (dict): Hyperparameters for activation function.
            use_weight_norm (bool): Whether to use weight norm.
                If set to true, it will be applied to all of the conv layers.
        """
        super().__init__()

        # check hyperparameters are valid
        assert kernel_size % 2 == 1, "Kernel size must be odd number."
        assert len(upsample_scales) == len(upsample_kernel_sizes)
        assert len(resblock_dilations) == len(resblock_kernel_sizes)

        # define modules
        self.num_upsamples = len(upsample_kernel_sizes)
        self.num_blocks = len(resblock_kernel_sizes)
        self.input_conv = torch.nn.Conv1d(in_channels,
                                          channels,
                                          kernel_size,
                                          1,
                                          padding=(kernel_size - 1) // 2, )
        self.upsamples = torch.nn.ModuleList()
        self.blocks = torch.nn.ModuleList()
        for i in range(len(upsample_kernel_sizes)):
            self.upsamples += [torch.nn.Sequential(getattr(torch.nn, nonlinear_activation)(**nonlinear_activation_params),
                                                   torch.nn.ConvTranspose1d(channels // (2 ** i),
                                                                            channels // (2 ** (i + 1)),
                                                                            upsample_kernel_sizes[i],
                                                                            upsample_scales[i],
                                                                            padding=(upsample_kernel_sizes[i] - upsample_scales[i]) // 2, ), )]
            for j in range(len(resblock_kernel_sizes)):
                self.blocks += [HiFiGANResidualBlock(kernel_size=resblock_kernel_sizes[j],
                                              channels=channels // (2 ** (i + 1)),
                                              dilations=resblock_dilations[j],
                                              bias=bias,
                                              use_additional_convs=use_additional_convs,
                                              nonlinear_activation=nonlinear_activation,
                                              nonlinear_activation_params=nonlinear_activation_params, )]
        self.output_conv = torch.nn.Sequential(
            # NOTE(kan-bayashi): follow official implementation but why
            #   using different slope parameter here? (0.1 vs. 0.01)
            torch.nn.LeakyReLU(),
            torch.nn.Conv1d(channels // (2 ** (i + 1)),
                            out_channels,
                            kernel_size,
                            1,
                            padding=(kernel_size - 1) // 2, ), torch.nn.Tanh(), )

        # apply weight norm
        self.apply_weight_norm()

        # reset parameters
        self.reset_parameters()

        if weights is not None:
            self.load_state_dict(weights)

    def forward(self, c):
        """
        Calculate forward propagation.

        Args:
            c (Tensor): Input tensor (B, in_channels, T).

        Returns:
            Tensor: Output tensor (B, out_channels, T).
            Tensor: intermediate result
            Tensor: another intermediate result
        """
        c = self.input_conv(c)
        for i in range(self.num_upsamples):
            c = self.upsamples[i](c)
            cs = 0.0  # initialize
            for j in range(self.num_blocks):
                cs += self.blocks[i * self.num_blocks + j](c)
            c = cs / self.num_blocks
        c = self.output_conv(c)

        return c

    def reset_parameters(self):
        """
        Reset parameters.

        This initialization follows the official implementation manner.
        https://github.com/jik876/hifi-gan/blob/master/models.py
        """

        def _reset_parameters(m):
            if isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                m.weight.data.normal_(0.0, 0.01)

        self.apply(_reset_parameters)

    def remove_weight_norm(self):
        """
        Remove weight normalization module from all of the layers.
        """

        def _remove_weight_norm(m):
            try:
                torch.nn.utils.remove_weight_norm(m)
            except ValueError:  # this module didn't have weight norm
                return

        self.apply(_remove_weight_norm)

    def apply_weight_norm(self):
        """
        Apply weight normalization module from all of the layers.
        """

        def _apply_weight_norm(m):
            if isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.ConvTranspose1d):
                torch.nn.utils.weight_norm(m)

        self.apply(_apply_weight_norm)

    def inference(self, c, normalize_before=False):
        """
        Perform inference.

        Args:
            c (Union[Tensor, ndarray]): Input tensor (T, in_channels).
            normalize_before (bool): Whether to perform normalization.

        Returns:
            Tensor: Output tensor (T ** prod(upsample_scales), out_channels).
        """
        if not isinstance(c, torch.Tensor):
            c = torch.tensor(c, dtype=torch.float).to(next(self.parameters()).device)
        if normalize_before:
            c = (c - self.mean) / self.scale
        c = self.forward(c.transpose(1, 0).unsqueeze(0))
        return c.squeeze(0).transpose(1, 0)
    

class Generate_TTS:
    def __init__(self,
                 language="eng",
                 text="I am the Strongest!",
                 save_path="demo.wav"):

        meter = pyloudnorm.Meter(24000)
        tts_model_path = hf_hub_download(repo_id="Flux9665/ToucanTTS", filename="ToucanTTS.pt")
        vocoder_model_path = hf_hub_download(repo_id="Flux9665/ToucanTTS", filename="Vocoder.pt")
        text_to_phone = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)
        checkpoint = torch.load(tts_model_path)
        phone2mel = ToucanTTS(weights=checkpoint["model"], config=checkpoint["config"])
        phone2mel.store_inverse_all()
        phone2mel = phone2mel.eval()
            
        vocoder_checkpoint = torch.load(vocoder_model_path, map_location="cpu")
        vocoder = HiFiGAN()
        vocoder.load_state_dict(vocoder_checkpoint)
        vocoder = vocoder.eval()
        vocoder.remove_weight_norm()

        phones = text_to_phone.string_to_tensor(text, input_phonemes=False)
        mel, durations, pitch, energy = phone2mel(phones,
                                                    return_duration_pitch_energy=True,
                                                                utterance_embedding=checkpoint["default_emb"],
                                                                durations=None,
                                                                pitch=None,
                                                                energy=None,
                                                                lang_id=get_language_id(language),
                                                                duration_scaling_factor=1.0,
                                                                pitch_variance_scale=1.0,
                                                                energy_variance_scale=1.0,
                                                                pause_duration_scaling_factor=1.0,
                                                                prosody_creativity=0.1)

        mel_clone = mel.clone()
        wave = vocoder(mel_clone.unsqueeze(0))
        wave = wave.squeeze().detach().cpu()
        wave = wave.numpy()
        sr = 24000
        try:
            loudness = meter.integrated_loudness(wave)
            wave = pyloudnorm.normalize.loudness(wave, loudness, -29.0)
        except ValueError:
            # if the audio is too short, a value error will arise
            pass

        silence = torch.zeros([400])
        silence2 = silence.clone()
        spoken_sentence = torch.tensor(wave).cpu()
        wav = torch.cat((silence2, spoken_sentence, silence), 0)
        soundfile.write(file=save_path, data=float2pcm(wav), samplerate=sr, subtype="PCM_16")

Generate_TTS()