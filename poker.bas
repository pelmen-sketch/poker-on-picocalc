CLEAR
OPTION EXPLICIT
OPTION DEFAULT INTEGER

CONST ColrBG     = RGB(0, 0, 0)
CONST ColrPanel  = RGB(0, 18, 8)
CONST ColrBright = RGB(40, 255, 110)
CONST ColrMid    = RGB(20, 170, 70)
CONST ColrDim    = RGB(10, 85, 35)
CONST ColrErrFg  = RGB(255, 60, 60)

CONST START_STACK   = 1000
CONST HANDS_PER_LVL = 6
CONST AI_TIME_MS    = 450
CONST NN_SCALE      = 128

DIM profIn(9), profH(19), profCand(19), profTau(19), oppState(3)
DIM profWin(19, 9), profWrec(19, 19), profBgate(19)
DIM profWtau(19, 9), profBtau(19)
DIM profWout(3, 19), profBout(3)

DIM vpipNum AS FLOAT, vpipDen AS FLOAT
DIM pfrNum AS FLOAT, pfrDen AS FLOAT
DIM foldNum AS FLOAT, foldDen AS FLOAT

DIM memIn(11), memH(19), memCand(19), memTau(19), memState(3)
DIM memWin(19, 11), memWrec(19, 19), memBgate(19)
DIM memWtau(19, 11), memBtau(19)
DIM memWout(3, 19), memBout(3)

DIM brainIn(17), brainH(27), brainCand(27), brainTau(27), brainState(5)
DIM brainWin(27, 17), brainWrec(27, 27), brainBgate(27)
DIM brainWtau(27, 17), brainBtau(27)
DIM brainWout(5, 27), brainBout(5)

DIM pfKanLut(3, 8), pfTactIn(9), pfCtxIn(10), pfH1(47), pfH2(23), pfOut(3)
DIM pfWT1(47, 9), pfBT1(47)
DIM pfWF(47, 10), pfBF(47)
DIM pfWT2(23, 47), pfBT2(23)
DIM pfWO(3, 23), pfBO(3)

DIM kanLut(4, 8), postTactIn(15), postCtxIn(13)
DIM postH1(47), postH2(23), postOut(3)
DIM postWT1(47, 15), postBT1(47)
DIM postWF(47, 13), postBF(47)
DIM postWT2(23, 47), postBT2(23)
DIM postWO(3, 23), postBO(3)

DIM momentum AS FLOAT
DIM styleShock, memShock, aiBarrels, pBarrels, prevWetInt, wetInt, wetDelta, isNewHandFlag
DIM blockerInt

DIM pfScore52(51, 51)
DIM cardRank(51), cardSuit(51), cardBit(51), straightLut(8191)
DIM deck(51), deckTop, remDeck(51), remCnt
DIM validP0(1127), validP1(1127), validPairCnt
DIM pCard(1), aiCard(1), board(4), boardCnt
DIM pStack, aiStack, pBet, aiBet, pot
DIM dealer, street, curTurn, handNum
DIM blindLvl, sbCur, bbCur
DIM raiseStep, minRaiseTo, sndOk
DIM endK$ LENGTH 8, endAsc
DIM pfAggressor, streetRaises
DIM aiActOut, aiRaiseAmt
DIM logLine$(3) LENGTH 40
DIM cachedHand$ LENGTH 20, cachedBoardCnt

DIM evCards(6), rCnt(14), sCnt(3), rSort(6), fMask(14)
DIM mcSeed, bitMask(51)

CLS ColrBG
FRAMEBUFFER CREATE
FRAMEBUFFER WRITE F

InitTables
InitSound
SUB InitTables
  LOCAL ti, tj, tr, tc, wi, wj, msk, hi, idx1, idx2, sc
  LOCAL pfTable(12, 12)
  FOR ti = 0 TO 51
    bitMask(ti) = 1 << ti
    cardRank(ti) = (ti MOD 13) + 2
    cardSuit(ti) = ti \ 13
    cardBit(ti) = 1 << (ti MOD 13)
  NEXT ti

  FOR msk = 0 TO 8191
    hi = 0
    IF (msk AND &B1000000001111) = &B1000000001111 THEN hi = 5
    FOR tr = 6 TO 14
      IF ((msk >> (tr - 6)) AND 31) = 31 THEN hi = tr
    NEXT tr
    straightLut(msk) = hi
  NEXT msk

  RESTORE PreflopData
  FOR tr = 0 TO 12
    FOR tc = 0 TO 12
      READ pfTable(tr, tc)
    NEXT tc
  NEXT tr

  FOR ti = 0 TO 51
    FOR tj = 0 TO 51
      idx1 = 14 - cardRank(ti)
      idx2 = 14 - cardRank(tj)
      IF idx1 = idx2 THEN
        sc = pfTable(idx1, idx2)
      ELSEIF cardSuit(ti) = cardSuit(tj) THEN
        IF idx1 < idx2 THEN sc = pfTable(idx1, idx2) ELSE sc = pfTable(idx2, idx1)
      ELSE
        IF idx1 > idx2 THEN sc = pfTable(idx1, idx2) ELSE sc = pfTable(idx2, idx1)
      ENDIF
      pfScore52(ti, tj) = sc
    NEXT tj
  NEXT ti

  RESTORE ProfilerNNData
  FOR wi = 0 TO 9 : FOR wj = 0 TO 19 : READ profWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 19 : FOR wj = 0 TO 19 : READ profWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ profBgate(wj) : NEXT wj
  FOR wi = 0 TO 9 : FOR wj = 0 TO 19 : READ profWtau(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ profBtau(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 3 : READ profWout(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ profBout(wj) : NEXT wj

  RESTORE MemoryNNData
  FOR wi = 0 TO 11 : FOR wj = 0 TO 19 : READ memWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 19 : FOR wj = 0 TO 19 : READ memWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ memBgate(wj) : NEXT wj
  FOR wi = 0 TO 11 : FOR wj = 0 TO 19 : READ memWtau(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 19 : READ memBtau(wj) : NEXT wj
  FOR wi = 0 TO 19 : FOR wj = 0 TO 3 : READ memWout(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ memBout(wj) : NEXT wj

  RESTORE BrainNNData
  FOR wi = 0 TO 17 : FOR wj = 0 TO 27 : READ brainWin(wj, wi) : NEXT wj : NEXT wi
  FOR wi = 0 TO 27 : FOR wj = 0 TO 27 : READ brainWrec(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 27 : READ brainBgate(wj) : NEXT wj
  FOR wi = 0 TO 17 : FOR wj = 0 TO 27 : READ brainWtau(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 27 : READ brainBtau(wj) : NEXT wj
  FOR wi = 0 TO 27 : FOR wj = 0 TO 5 : READ brainWout(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 5 : READ brainBout(wj) : NEXT wj

  RESTORE PreflopNNData
  FOR wi = 0 TO 3 : FOR wj = 0 TO 8 : READ pfKanLut(wi, wj) : NEXT wj : NEXT wi
  FOR wi = 0 TO 9 : FOR wj = 0 TO 47 : READ pfWT1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ pfBT1(wj) : NEXT wj
  FOR wi = 0 TO 10 : FOR wj = 0 TO 47 : READ pfWF(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ pfBF(wj) : NEXT wj
  FOR wi = 0 TO 47 : FOR wj = 0 TO 23 : READ pfWT2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ pfBT2(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 3 : READ pfWO(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ pfBO(wj) : NEXT wj

  RESTORE PostflopNNData
  FOR wi = 0 TO 4 : FOR wj = 0 TO 8 : READ kanLut(wi, wj) : NEXT wj : NEXT wi
  FOR wi = 0 TO 15 : FOR wj = 0 TO 47 : READ postWT1(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ postBT1(wj) : NEXT wj
  FOR wi = 0 TO 13 : FOR wj = 0 TO 47 : READ postWF(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 47 : READ postBF(wj) : NEXT wj
  FOR wi = 0 TO 47 : FOR wj = 0 TO 23 : READ postWT2(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 23 : READ postBT2(wj) : NEXT wj
  FOR wi = 0 TO 23 : FOR wj = 0 TO 3 : READ postWO(wj, wi) : NEXT wj : NEXT wi
  FOR wj = 0 TO 3 : READ postBO(wj) : NEXT wj

  RANDOMIZE TIMER
  mcSeed = (INT(TIMER) AND 2147483647) OR 104729
END SUB

SUB InitSound
  sndOk = 0
  ON ERROR SKIP 1
  PLAY STOP
  ON ERROR SKIP 1
  PLAY BBC ENVELOPE 1, 1, 0,0,0, 0,0,0, 127, -35, 0, -127, 60, 0
  IF MM.ERRNO = 0 THEN
    ON ERROR SKIP 1
    PLAY BBC ENVELOPE 2, 1, 0,0,0, 0,0,0, 127, -15, 0, -127, 40, 0
    ON ERROR SKIP 1
    PLAY BBC ENVELOPE 3, 1, 0,0,0, 0,0,0, 95, -55, -25, -127, 30, 0
    ON ERROR SKIP 1
    PLAY VOLUME 85, 85
    sndOk = 1
  ENDIF
END SUB
FUNCTION FloorDiv(num, den)
  IF num >= 0 THEN
    FloorDiv = num \ den
  ELSE
    FloorDiv = (num - den + 1) \ den
  ENDIF
END FUNCTION

SUB ExitGame
  PLAY STOP
  FRAMEBUFFER CLOSE
  CLS ColrBG
  PAUSE 150
  RUN "explorer.bas"
END SUB

SUB PlaySfx(sfxId)
  IF sndOk = 0 THEN EXIT SUB
  ON ERROR SKIP 99
  SELECT CASE sfxId
    CASE 0
      PLAY BBC SOUND &H10, 3, 4, 1
    CASE 1
      PLAY BBC SOUND &H11, 1, 180, 2
      PLAY BBC SOUND 2, 1, 220, 2
    CASE 2
      PLAY BBC SOUND &H10, 3, 5, 1
      PLAY BBC SOUND &H11, 2, 140, 1
    CASE 3
      PLAY BBC SOUND &H10, 3, 7, 2
    CASE 4
      PLAY BBC SOUND &H12, 2, 130, 3
      PLAY BBC SOUND 2, 2, 165, 3
      PLAY BBC SOUND 3, 2, 195, 5
    CASE 5
      PLAY BBC SOUND &H12, 2, 95, 4
      PLAY BBC SOUND 2, 2, 75, 6
  END SELECT
  ON ERROR ABORT
END SUB

SUB AddLog(msg$)
  LOCAL li
  FOR li = 0 TO 2
    logLine$(li) = logLine$(li + 1)
  NEXT li
  logLine$(3) = LEFT$(msg$, 36)
END SUB

SUB ShuffleDeck
  LOCAL si, sj, stmp
  FOR si = 0 TO 51 : deck(si) = si : NEXT si
  FOR si = 51 TO 1 STEP -1
    mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
    sj = (mcSeed >> 8) MOD (si + 1)
    stmp = deck(si) : deck(si) = deck(sj) : deck(sj) = stmp
  NEXT si
  deckTop = 0
END SUB

FUNCTION TakeCard()
  TakeCard = deck(deckTop)
  deckTop = deckTop + 1
END FUNCTION

SUB EvalHand(c1, c2, bCnt, scoreOut AS FLOAT, nameOut$)
  LOCAL n, ei, ej, er, es
  LOCAL flushSuit, straightHi, strFlushHi
  LOCAL quadR, tripR1, tripR2, pairR1, pairR2, runLen, etmp
  LOCAL k1, k2, k3, k4, k5, fCnt

  evCards(0) = c1 : evCards(1) = c2
  FOR ei = 0 TO bCnt - 1 : evCards(2 + ei) = board(ei) : NEXT ei
  n = 2 + bCnt

  MATH SET 0, rCnt()
  MATH SET 0, sCnt()

  FOR ei = 0 TO n - 1
    er = cardRank(evCards(ei))
    es = cardSuit(evCards(ei))
    rCnt(er) = rCnt(er) + 1
    sCnt(es) = sCnt(es) + 1
  NEXT ei

  flushSuit = -1
  FOR es = 0 TO 3
    IF sCnt(es) >= 5 THEN flushSuit = es : EXIT FOR
  NEXT es

  strFlushHi = 0
  IF flushSuit >= 0 THEN
    MATH SET 0, fMask()
    FOR ei = 0 TO n - 1
      IF cardSuit(evCards(ei)) = flushSuit THEN
        er = cardRank(evCards(ei))
        fMask(er) = 1
        IF er = 14 THEN fMask(1) = 1
      ENDIF
    NEXT ei
    runLen = 0
    FOR er = 1 TO 14
      IF fMask(er) = 1 THEN
        runLen = runLen + 1
        IF runLen >= 5 THEN strFlushHi = er
      ELSE
        runLen = 0
      ENDIF
    NEXT er
  ENDIF

  IF strFlushHi > 0 THEN
    scoreOut = 8000000.0 + strFlushHi * 1000.0
    IF strFlushHi = 14 THEN nameOut$ = "RL FLUSH" ELSE nameOut$ = "STR FLUSH"
    EXIT SUB
  ENDIF

  quadR = 0 : tripR1 = 0 : tripR2 = 0 : pairR1 = 0 : pairR2 = 0
  FOR er = 14 TO 2 STEP -1
    IF rCnt(er) = 4 THEN
      quadR = er
    ELSEIF rCnt(er) = 3 THEN
      IF tripR1 = 0 THEN
        tripR1 = er
      ELSEIF tripR2 = 0 THEN
        tripR2 = er
      ENDIF
    ELSEIF rCnt(er) = 2 THEN
      IF pairR1 = 0 THEN
        pairR1 = er
      ELSEIF pairR2 = 0 THEN
        pairR2 = er
      ENDIF
    ENDIF
  NEXT er

  IF quadR > 0 THEN
    k1 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> quadR AND rCnt(er) > 0 THEN k1 = er : EXIT FOR
    NEXT er
    scoreOut = 7000000.0 + quadR * 1000.0 + k1
    nameOut$ = "4 OF A KIND"
    EXIT SUB
  ENDIF

  IF tripR1 > 0 AND (tripR2 > 0 OR pairR1 > 0) THEN
    k1 = MAX(tripR2, pairR1)
    scoreOut = 6000000.0 + tripR1 * 1000.0 + k1
    nameOut$ = "FULL HOUSE"
    EXIT SUB
  ENDIF

  IF flushSuit >= 0 THEN
    fCnt = 0
    FOR ei = 0 TO n - 1
      IF cardSuit(evCards(ei)) = flushSuit THEN
        rSort(fCnt) = cardRank(evCards(ei))
        fCnt = fCnt + 1
      ENDIF
    NEXT ei
    FOR ei = 0 TO fCnt - 2
      FOR ej = ei + 1 TO fCnt - 1
        IF rSort(ej) > rSort(ei) THEN etmp = rSort(ei) : rSort(ei) = rSort(ej) : rSort(ej) = etmp
      NEXT ej
    NEXT ei
    scoreOut = 5000000.0 + rSort(0) * 50000.0 + rSort(1) * 3000.0 + rSort(2) * 200.0 + rSort(3) * 14.0 + rSort(4)
    nameOut$ = "FLUSH"
    EXIT SUB
  ENDIF

  straightHi = 0
  runLen = 0
  FOR er = 1 TO 14
    IF (er = 1 AND rCnt(14) > 0) OR (er >= 2 AND rCnt(er) > 0) THEN
      runLen = runLen + 1
      IF runLen >= 5 THEN straightHi = er
    ELSE
      runLen = 0
    ENDIF
  NEXT er

  IF straightHi > 0 THEN
    scoreOut = 4000000.0 + straightHi * 1000.0
    nameOut$ = "STRAIGHT"
    EXIT SUB
  ENDIF

  IF tripR1 > 0 THEN
    k1 = 0 : k2 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> tripR1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
          EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    scoreOut = 3000000.0 + tripR1 * 1000.0 + k1 * 20.0 + k2
    nameOut$ = "3 OF A KIND"
    EXIT SUB
  ENDIF

  IF pairR1 > 0 AND pairR2 > 0 THEN
    k1 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> pairR1 AND er <> pairR2 AND rCnt(er) > 0 THEN k1 = er : EXIT FOR
    NEXT er
    scoreOut = 2000000.0 + pairR1 * 2000.0 + pairR2 * 100.0 + k1
    nameOut$ = "TWO PAIR"
    EXIT SUB
  ENDIF

  IF pairR1 > 0 THEN
    k1 = 0 : k2 = 0 : k3 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> pairR1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
        ELSEIF k3 = 0 THEN
          k3 = er
          EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    scoreOut = 1000000.0 + pairR1 * 5000.0 + k1 * 200.0 + k2 * 15.0 + k3
    nameOut$ = "PAIR"
    EXIT SUB
  ENDIF

  k1 = 0 : k2 = 0 : k3 = 0 : k4 = 0 : k5 = 0
  FOR er = 14 TO 2 STEP -1
    IF rCnt(er) > 0 THEN
      IF k1 = 0 THEN
        k1 = er
      ELSEIF k2 = 0 THEN
        k2 = er
      ELSEIF k3 = 0 THEN
        k3 = er
      ELSEIF k4 = 0 THEN
        k4 = er
      ELSEIF k5 = 0 THEN
        k5 = er
        EXIT FOR
      ENDIF
    ENDIF
  NEXT er
  scoreOut = k1 * 50000.0 + k2 * 3000.0 + k3 * 200.0 + k4 * 14.0 + k5
  nameOut$ = "HIGH CARD"
END SUB
FUNCTION EvalFast7(c0, c1, b0, b1, b2, b3, b4)
  LOCAL s0, s1, s2, s3, m0, m1, m2, m3, rMsk, flMsk, stHi
  LOCAL er, es, rb, qR, t1, t2, p1, p2, k1, k2, k3, k4, k5

  s0 = 0 : s1 = 0 : s2 = 0 : s3 = 0
  m0 = 0 : m1 = 0 : m2 = 0 : m3 = 0
  rMsk = 0
  rCnt(2)=0:rCnt(3)=0:rCnt(4)=0:rCnt(5)=0:rCnt(6)=0:rCnt(7)=0:rCnt(8)=0
  rCnt(9)=0:rCnt(10)=0:rCnt(11)=0:rCnt(12)=0:rCnt(13)=0:rCnt(14)=0

  er = cardRank(c0) : es = cardSuit(c0) : rb = cardBit(c0)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(c1) : es = cardSuit(c1) : rb = cardBit(c1)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b0) : es = cardSuit(b0) : rb = cardBit(b0)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b1) : es = cardSuit(b1) : rb = cardBit(b1)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b2) : es = cardSuit(b2) : rb = cardBit(b2)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b3) : es = cardSuit(b3) : rb = cardBit(b3)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  er = cardRank(b4) : es = cardSuit(b4) : rb = cardBit(b4)
  rCnt(er) = rCnt(er) + 1 : rMsk = rMsk OR rb
  SELECT CASE es
    CASE 0 : s0 = s0 + 1 : m0 = m0 OR rb
    CASE 1 : s1 = s1 + 1 : m1 = m1 OR rb
    CASE 2 : s2 = s2 + 1 : m2 = m2 OR rb
    CASE 3 : s3 = s3 + 1 : m3 = m3 OR rb
  END SELECT

  flMsk = 0
  IF s0 >= 5 THEN
    flMsk = m0
  ELSEIF s1 >= 5 THEN
    flMsk = m1
  ELSEIF s2 >= 5 THEN
    flMsk = m2
  ELSEIF s3 >= 5 THEN
    flMsk = m3
  ENDIF

  IF flMsk > 0 THEN
    stHi = straightLut(flMsk)
    IF stHi > 0 THEN EvalFast7 = 8000000 + stHi * 1000 : EXIT FUNCTION
    k1 = 0 : k2 = 0 : k3 = 0 : k4 = 0 : k5 = 0
    FOR er = 14 TO 2 STEP -1
      IF (flMsk AND bitMask(er - 2)) <> 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
        ELSEIF k3 = 0 THEN
          k3 = er
        ELSEIF k4 = 0 THEN
          k4 = er
        ELSE
          k5 = er : EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    EvalFast7 = 5000000 + k1 * 50000 + k2 * 3000 + k3 * 200 + k4 * 14 + k5 : EXIT FUNCTION
  ENDIF

  qR = 0 : t1 = 0 : t2 = 0 : p1 = 0 : p2 = 0
  FOR er = 14 TO 2 STEP -1
    es = rCnt(er)
    IF es = 4 THEN
      qR = er
    ELSEIF es = 3 THEN
      IF t1 = 0 THEN t1 = er ELSE IF t2 = 0 THEN t2 = er
    ELSEIF es = 2 THEN
      IF p1 = 0 THEN p1 = er ELSE IF p2 = 0 THEN p2 = er
    ENDIF
  NEXT er

  IF qR > 0 THEN
    FOR er = 14 TO 2 STEP -1
      IF er <> qR AND rCnt(er) > 0 THEN EvalFast7 = 7000000 + qR * 1000 + er : EXIT FUNCTION
    NEXT er
  ENDIF

  IF t1 > 0 AND (t2 > 0 OR p1 > 0) THEN
    EvalFast7 = 6000000 + t1 * 1000 + MAX(t2, p1) : EXIT FUNCTION
  ENDIF

  stHi = straightLut(rMsk)
  IF stHi > 0 THEN EvalFast7 = 4000000 + stHi * 1000 : EXIT FUNCTION

  IF t1 > 0 THEN
    k1 = 0 : k2 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> t1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN k1 = er ELSE k2 = er : EXIT FOR
      ENDIF
    NEXT er
    EvalFast7 = 3000000 + t1 * 1000 + k1 * 20 + k2 : EXIT FUNCTION
  ENDIF

  IF p1 > 0 AND p2 > 0 THEN
    FOR er = 14 TO 2 STEP -1
      IF er <> p1 AND er <> p2 AND rCnt(er) > 0 THEN EvalFast7 = 2000000 + p1 * 2000 + p2 * 100 + er : EXIT FUNCTION
    NEXT er
  ENDIF

  IF p1 > 0 THEN
    k1 = 0 : k2 = 0 : k3 = 0
    FOR er = 14 TO 2 STEP -1
      IF er <> p1 AND rCnt(er) > 0 THEN
        IF k1 = 0 THEN
          k1 = er
        ELSEIF k2 = 0 THEN
          k2 = er
        ELSE
          k3 = er : EXIT FOR
        ENDIF
      ENDIF
    NEXT er
    EvalFast7 = 1000000 + p1 * 5000 + k1 * 200 + k2 * 15 + k3 : EXIT FUNCTION
  ENDIF

  k1 = 0 : k2 = 0 : k3 = 0 : k4 = 0 : k5 = 0
  FOR er = 14 TO 2 STEP -1
    IF rCnt(er) > 0 THEN
      IF k1 = 0 THEN
        k1 = er
      ELSEIF k2 = 0 THEN
        k2 = er
      ELSEIF k3 = 0 THEN
        k3 = er
      ELSEIF k4 = 0 THEN
        k4 = er
      ELSE
        k5 = er : EXIT FOR
      ENDIF
    ENDIF
  NEXT er
  EvalFast7 = k1 * 50000 + k2 * 3000 + k3 * 200 + k4 * 14 + k5
END FUNCTION
FUNCTION CalcMonteCarloEquity() AS FLOAT
  LOCAL usedMask, mi, mj, sims, wins, ties, aiSc, plSc
  LOCAL b0, b1, b2, b3, b4, p0, p1, pIdx, idx3, idx4, deadline
  LOCAL minPfScore, cA, cB, isPairOpp

  usedMask = bitMask(aiCard(0)) OR bitMask(aiCard(1))
  FOR mi = 0 TO boardCnt - 1
    usedMask = usedMask OR bitMask(board(mi))
  NEXT mi

  remCnt = 0
  FOR mi = 0 TO 51
    IF (usedMask AND bitMask(mi)) = 0 THEN
      remDeck(remCnt) = mi
      remCnt = remCnt + 1
    ENDIF
  NEXT mi

  minPfScore = 14 + (brainState(3) * 60) \ NN_SCALE
  IF pfAggressor = 0 THEN minPfScore = minPfScore + 8
  IF streetRaises > 0 THEN minPfScore = minPfScore + streetRaises * 10
  IF minPfScore > 82 THEN minPfScore = 82

  validPairCnt = 0
  FOR mi = 0 TO remCnt - 2
    cA = remDeck(mi)
    FOR mj = mi + 1 TO remCnt - 1
      cB = remDeck(mj)
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      isPairOpp = (cardRank(cA) = cardRank(cB))
      IF pfScore52(cA, cB) >= minPfScore OR (isPairOpp AND ((mcSeed >> 16) AND 1) = 0) OR ((mcSeed >> 16) AND 7) = 0 THEN
        validP0(validPairCnt) = cA
        validP1(validPairCnt) = cB
        validPairCnt = validPairCnt + 1
      ENDIF
    NEXT mj
  NEXT mi

  IF validPairCnt = 0 THEN
    FOR mi = 0 TO remCnt - 2
      FOR mj = mi + 1 TO remCnt - 1
        validP0(validPairCnt) = remDeck(mi)
        validP1(validPairCnt) = remDeck(mj)
        validPairCnt = validPairCnt + 1
      NEXT mj
    NEXT mi
  ENDIF

  b0 = board(0) : b1 = board(1) : b2 = board(2)
  IF boardCnt >= 4 THEN b3 = board(3)
  IF boardCnt >= 5 THEN b4 = board(4)

  sims = 0 : wins = 0 : ties = 0
  deadline = INT(TIMER) + AI_TIME_MS

  DO
    mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
    pIdx = (mcSeed >> 8) MOD validPairCnt
    p0 = validP0(pIdx) : p1 = validP1(pIdx)

    IF boardCnt = 3 THEN
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx3 = (mcSeed >> 8) MOD remCnt
      b3 = remDeck(idx3)
      IF b3 = p0 OR b3 = p1 THEN
        idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
        b3 = remDeck(idx3)
        IF b3 = p0 OR b3 = p1 THEN
          idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
          b3 = remDeck(idx3)
        ENDIF
      ENDIF

      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx4 = (mcSeed >> 8) MOD remCnt
      b4 = remDeck(idx4)
      IF b4 = p0 OR b4 = p1 OR b4 = b3 THEN
        idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
        b4 = remDeck(idx4)
        IF b4 = p0 OR b4 = p1 OR b4 = b3 THEN
          idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
          b4 = remDeck(idx4)
          IF b4 = p0 OR b4 = p1 OR b4 = b3 THEN
            idx4 = idx4 + 1 : IF idx4 >= remCnt THEN idx4 = 0
            b4 = remDeck(idx4)
          ENDIF
        ENDIF
      ENDIF
    ELSEIF boardCnt = 4 THEN
      mcSeed = (mcSeed * 1664525 + 1013904223) AND 2147483647
      idx3 = (mcSeed >> 8) MOD remCnt
      b4 = remDeck(idx3)
      IF b4 = p0 OR b4 = p1 THEN
        idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
        b4 = remDeck(idx3)
        IF b4 = p0 OR b4 = p1 THEN
          idx3 = idx3 + 1 : IF idx3 >= remCnt THEN idx3 = 0
          b4 = remDeck(idx3)
        ENDIF
      ENDIF
    ENDIF

    aiSc = EvalFast7(aiCard(0), aiCard(1), b0, b1, b2, b3, b4)
    plSc = EvalFast7(p0, p1, b0, b1, b2, b3, b4)

    IF aiSc > plSc THEN
      wins = wins + 1
    ELSEIF aiSc = plSc THEN
      ties = ties + 1
    ENDIF

    sims = sims + 1
    IF (sims AND 31) = 0 THEN
      IF TIMER >= deadline THEN EXIT DO
    ENDIF
  LOOP

  IF sims > 0 THEN
    CalcMonteCarloEquity = (wins + ties * 0.5) / sims
  ELSE
    CalcMonteCarloEquity = 0.5
  ENDIF
END FUNCTION
FUNCTION EvalKAN(featIdx, rawVal)
  LOCAL v, idx, rem, y0, y1
  v = rawVal
  IF v < 0 THEN v = 0
  IF v > NN_SCALE THEN v = NN_SCALE
  IF v >= NN_SCALE THEN
    EvalKAN = kanLut(featIdx, 8)
  ELSE
    idx = v >> 4
    rem = v AND 15
    y0 = kanLut(featIdx, idx)
    y1 = kanLut(featIdx, idx + 1)
    EvalKAN = y0 + ((y1 - y0) * rem) \ 16
  ENDIF
END FUNCTION

FUNCTION EvalPfKAN(featIdx, rawVal)
  LOCAL v, idx, rem, y0, y1
  v = rawVal
  IF v < 0 THEN v = 0
  IF v > NN_SCALE THEN v = NN_SCALE
  IF v >= NN_SCALE THEN
    EvalPfKAN = pfKanLut(featIdx, 8)
  ELSE
    idx = v >> 4
    rem = v AND 15
    y0 = pfKanLut(featIdx, idx)
    y1 = pfKanLut(featIdx, idx + 1)
    EvalPfKAN = y0 + ((y1 - y0) * rem) \ 16
  ENDIF
END FUNCTION

SUB UpdateProfiler(actTypeInt, betToPotInt, facedBetInt, sdStrInt)
  LOCAL wi, wj, acc, zt, tau, isAggrInt, wObsInt
  LOCAL vpipB AS FLOAT, pfrB AS FLOAT, foldB AS FLOAT, totalObs AS FLOAT, bayesUnc AS FLOAT
  LOCAL expAggr AS FLOAT, surprise AS FLOAT, betNorm AS FLOAT, wObsF AS FLOAT

  IF actTypeInt >= 80 THEN isAggrInt = NN_SCALE ELSE isAggrInt = 0
  betNorm = (betToPotInt * 2.0) / NN_SCALE

  IF vpipDen > 12.0 THEN vpipNum = vpipNum * 0.875 : vpipDen = vpipDen * 0.875
  IF pfrDen > 12.0 THEN pfrNum = pfrNum * 0.875 : pfrDen = pfrDen * 0.875
  IF foldDen > 12.0 THEN foldNum = foldNum * 0.875 : foldDen = foldDen * 0.875

  IF sdStrInt > 0 THEN
    IF pBarrels > 0 OR pfAggressor = 0 THEN
      IF sdStrInt < 32 THEN
        pfrNum = MIN(pfrDen, pfrNum + 0.6)
        surprise = ABS(1.0 - (pfrNum / pfrDen)) * 0.75
      ELSEIF sdStrInt > 80 THEN
        pfrNum = MAX(0.1, pfrNum - 0.3)
        surprise = 0.10
      ELSE
        surprise = 0.10
      ENDIF
    ELSE
      IF sdStrInt > 90 THEN
        vpipNum = MAX(0.2, vpipNum - 0.4)
        surprise = ABS(1.0 - (vpipNum / vpipDen)) * 0.65
      ELSEIF sdStrInt < 60 THEN
        vpipNum = MIN(vpipDen, vpipNum + 0.3)
        surprise = 0.10
      ELSE
        surprise = 0.10
      ENDIF
    ENDIF
  ELSE
    IF street = 0 THEN
      vpipDen = vpipDen + 1.0
      IF actTypeInt > 12 THEN vpipNum = vpipNum + 1.0
      pfrDen = pfrDen + 1.0
      IF isAggrInt > 64 THEN pfrNum = pfrNum + 1.0
    ENDIF

    IF facedBetInt > 0 THEN
      IF actTypeInt < 12 THEN
        wObsInt = MIN(176, MAX(80, 192 - facedBetInt))
        wObsF = wObsInt / 128.0
        foldDen = foldDen + wObsF
        foldNum = foldNum + wObsF
      ELSE
        wObsInt = MIN(176, MAX(80, 64 + facedBetInt))
        wObsF = wObsInt / 128.0
        foldDen = foldDen + wObsF
      ENDIF
    ENDIF

    expAggr = 0.5 * (vpipNum / vpipDen) + 0.5 * (pfrNum / pfrDen)
    IF actTypeInt < 12 THEN
      surprise = ABS(1.0 - (foldNum / foldDen))
    ELSEIF isAggrInt > 64 THEN
      surprise = ABS(1.0 - expAggr)
      IF betNorm > 1.3 THEN surprise = surprise + 0.25
    ELSE
      surprise = ABS(0.5 - (vpipNum / vpipDen)) * 0.5
    ENDIF
  ENDIF

  IF surprise > 1.0 THEN surprise = 1.0

  vpipB = vpipNum / vpipDen
  pfrB = pfrNum / pfrDen
  foldB = foldNum / foldDen
  totalObs = (vpipDen - 3.0) + (foldDen - 3.0)
  IF totalObs < 0.0 THEN totalObs = 0.0
  bayesUnc = 3.0 / (totalObs + 3.0)

  profIn(0) = actTypeInt
  profIn(1) = betToPotInt
  profIn(2) = (street * NN_SCALE) \ 3
  profIn(3) = isAggrInt
  profIn(4) = INT(vpipB * NN_SCALE)
  profIn(5) = INT(pfrB * NN_SCALE)
  profIn(6) = INT(foldB * NN_SCALE)
  profIn(7) = INT(bayesUnc * NN_SCALE)
  profIn(8) = INT(surprise * NN_SCALE)
  profIn(9) = sdStrInt

  FOR wj = 0 TO 19
    acc = profBgate(wj)
    FOR wi = 0 TO 9
      acc = acc + profIn(wi) * profWin(wj, wi)
    NEXT wi
    FOR wi = 0 TO 19
      acc = acc + profH(wi) * profWrec(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    profCand(wj) = acc

    zt = profBtau(wj)
    FOR wi = 0 TO 9
      zt = zt + profIn(wi) * profWtau(wj, wi)
    NEXT wi
    tau = FloorDiv(zt, NN_SCALE) + (NN_SCALE \ 2)
    IF tau < 16 THEN tau = 16
    IF tau > NN_SCALE THEN tau = NN_SCALE
    profTau(wj) = tau
  NEXT wj

  FOR wj = 0 TO 19
    profH(wj) = FloorDiv(profH(wj) * (NN_SCALE - profTau(wj)) + profCand(wj) * profTau(wj), NN_SCALE)
  NEXT wj

  FOR wj = 0 TO 3
    acc = profBout(wj)
    FOR wi = 0 TO 19
      acc = acc + profH(wi) * profWout(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    oppState(wj) = acc
  NEXT wj
END SUB
SUB UpdateMemory(actorInt, actTypeInt, betNormInt, sdBluffInt, sdNutsInt)
  LOCAL wi, wj, acc, zt, tau, potNormInt, raisesNormInt, inPosInt
  potNormInt = MIN(NN_SCALE, (pot * NN_SCALE) \ MAX(1, bbCur * 15))
  raisesNormInt = MIN(NN_SCALE, (streetRaises * NN_SCALE) \ 3)
  IF dealer = 1 THEN inPosInt = NN_SCALE ELSE inPosInt = 0

  memIn(0) = actorInt
  memIn(1) = actTypeInt
  memIn(2) = betNormInt
  memIn(3) = (street * NN_SCALE) \ 3
  memIn(4) = wetInt
  memIn(5) = potNormInt
  memIn(6) = raisesNormInt
  memIn(7) = inPosInt
  memIn(8) = isNewHandFlag
  memIn(9) = sdBluffInt
  memIn(10) = sdNutsInt
  memIn(11) = wetDelta

  FOR wj = 0 TO 19
    acc = memBgate(wj)
    FOR wi = 0 TO 11
      acc = acc + memIn(wi) * memWin(wj, wi)
    NEXT wi
    FOR wi = 0 TO 19
      acc = acc + memH(wi) * memWrec(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memCand(wj) = acc

    zt = memBtau(wj)
    FOR wi = 0 TO 11
      zt = zt + memIn(wi) * memWtau(wj, wi)
    NEXT wi
    tau = FloorDiv(zt, NN_SCALE) + (NN_SCALE \ 2)
    IF tau < 16 THEN tau = 16
    IF tau > NN_SCALE THEN tau = NN_SCALE
    memTau(wj) = tau
  NEXT wj

  FOR wj = 0 TO 19
    memH(wj) = FloorDiv(memH(wj) * (NN_SCALE - memTau(wj)) + memCand(wj) * memTau(wj), NN_SCALE)
  NEXT wj

  FOR wj = 0 TO 3
    acc = memBout(wj)
    FOR wi = 0 TO 19
      acc = acc + memH(wi) * memWout(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    memState(wj) = acc
  NEXT wj

  isNewHandFlag = 0
  wetDelta = 0
END SUB

SUB UpdateBrain
  LOCAL wi, wj, acc, zt, tau, fStyleShock, fMemShock, toCall, effStack, bbLeftInt, poInt, momInt
  IF styleShock < 35 THEN fStyleShock = 0 ELSE fStyleShock = styleShock
  IF memShock < 35 THEN fMemShock = 0 ELSE fMemShock = memShock

  toCall = pBet - aiBet
  IF toCall < 0 THEN toCall = 0
  effStack = MIN(aiStack, pStack + toCall)
  bbLeftInt = MIN(NN_SCALE, (effStack * NN_SCALE) \ MAX(1, bbCur * 25))
  IF pot + toCall > 0 THEN poInt = (toCall * NN_SCALE) \ (pot + toCall) ELSE poInt = 0
  momInt = INT(momentum * NN_SCALE)

  brainIn(0) = oppState(0)
  brainIn(1) = oppState(1)
  brainIn(2) = oppState(2)
  brainIn(3) = oppState(3)
  brainIn(4) = memState(0)
  brainIn(5) = memState(1)
  brainIn(6) = memState(2)
  brainIn(7) = memState(3)
  brainIn(8) = bbLeftInt
  brainIn(9) = poInt
  brainIn(10) = (street * NN_SCALE) \ 3
  brainIn(11) = momInt
  brainIn(12) = fStyleShock
  brainIn(13) = fMemShock
  brainIn(14) = (fStyleShock * 8) \ 10
  brainIn(15) = (fStyleShock * 7) \ 10
  brainIn(16) = (fMemShock * 8) \ 10
  brainIn(17) = (fMemShock * 9) \ 10

  FOR wj = 0 TO 27
    acc = brainBgate(wj)
    FOR wi = 0 TO 17
      acc = acc + brainIn(wi) * brainWin(wj, wi)
    NEXT wi
    FOR wi = 0 TO 27
      acc = acc + brainH(wi) * brainWrec(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainCand(wj) = acc

    zt = brainBtau(wj)
    FOR wi = 0 TO 17
      zt = zt + brainIn(wi) * brainWtau(wj, wi)
    NEXT wi
    tau = FloorDiv(zt, NN_SCALE) + (NN_SCALE \ 2)
    IF tau < 16 THEN tau = 16
    IF tau > NN_SCALE THEN tau = NN_SCALE
    brainTau(wj) = tau
  NEXT wj

  FOR wj = 0 TO 27
    brainH(wj) = FloorDiv(brainH(wj) * (NN_SCALE - brainTau(wj)) + brainCand(wj) * brainTau(wj), NN_SCALE)
  NEXT wj

  FOR wj = 0 TO 5
    acc = brainBout(wj)
    FOR wi = 0 TO 27
      acc = acc + brainH(wi) * brainWout(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    brainState(wj) = acc
  NEXT wj

  styleShock = 0
  memShock = 0
END SUB
SUB CalcBoardWetness
  LOCAL wi, cTmp, rBit, kRun
  LOCAL bSuit(3), bRank(14), brMsk
  MATH SET 0, bSuit()
  MATH SET 0, bRank()
  wetInt = 0
  brMsk = 0
  FOR wi = 0 TO boardCnt - 1
    cTmp = board(wi)
    bSuit(cardSuit(cTmp)) = bSuit(cardSuit(cTmp)) + 1
    bRank(cardRank(cTmp)) = bRank(cardRank(cTmp)) + 1
    brMsk = brMsk OR cardBit(cTmp)
  NEXT wi
  IF bSuit(0) >= 3 OR bSuit(1) >= 3 OR bSuit(2) >= 3 OR bSuit(3) >= 3 THEN
    wetInt = wetInt + 58
  ELSEIF bSuit(0) = 2 OR bSuit(1) = 2 OR bSuit(2) = 2 OR bSuit(3) = 2 THEN
    wetInt = wetInt + 26
  ENDIF
  FOR wi = 2 TO 14
    IF bRank(wi) >= 2 THEN wetInt = wetInt + 32 : EXIT FOR
  NEXT wi
  FOR wi = 0 TO 9
    rBit = (brMsk >> wi) AND 15
    kRun = (rBit AND 1) + ((rBit >> 1) AND 1) + ((rBit >> 2) AND 1) + ((rBit >> 3) AND 1)
    IF kRun >= 3 THEN wetInt = wetInt + 38 : EXIT FOR
  NEXT wi
  IF wetInt > NN_SCALE THEN wetInt = NN_SCALE

  wetDelta = MIN(110, MAX(0, wetInt - prevWetInt))
  prevWetInt = wetInt
  IF wetDelta >= 38 THEN memShock = MAX(memShock, MIN(NN_SCALE, wetDelta * 2))
END SUB

SUB CalcBlockerScore
  LOCAL wi, ws, cTmp, flSuit, topBrdR, brMsk, fullMsk, rBit, kRun
  LOCAL bSuit(3)
  MATH SET 0, bSuit()
  blockerInt = 0
  topBrdR = 0
  brMsk = 0
  FOR wi = 0 TO boardCnt - 1
    cTmp = board(wi)
    bSuit(cardSuit(cTmp)) = bSuit(cardSuit(cTmp)) + 1
    IF cardRank(cTmp) > topBrdR THEN topBrdR = cardRank(cTmp)
    brMsk = brMsk OR cardBit(cTmp)
  NEXT wi

  flSuit = -1
  FOR ws = 0 TO 3
    IF bSuit(ws) >= 3 THEN flSuit = ws : EXIT FOR
  NEXT ws

  IF flSuit >= 0 THEN
    FOR wi = 0 TO 1
      cTmp = aiCard(wi)
      IF cardSuit(cTmp) = flSuit THEN
        IF cardRank(cTmp) = 14 THEN
          blockerInt = blockerInt + 95
        ELSEIF cardRank(cTmp) = 13 THEN
          blockerInt = blockerInt + 70
        ELSEIF cardRank(cTmp) >= 11 THEN
          blockerInt = blockerInt + 42
        ELSE
          blockerInt = blockerInt + 22
        ENDIF
      ENDIF
    NEXT wi
  ENDIF

  fullMsk = brMsk OR cardBit(aiCard(0)) OR cardBit(aiCard(1))
  fullMsk = (fullMsk << 1) OR ((fullMsk >> 12) AND 1)
  FOR wi = 0 TO 9
    rBit = (fullMsk >> wi) AND 31
    kRun = (rBit AND 1) + ((rBit >> 1) AND 1) + ((rBit >> 2) AND 1) + ((rBit >> 3) AND 1) + ((rBit >> 4) AND 1)
    IF kRun = 5 THEN
      IF straightLut(brMsk) = 0 THEN blockerInt = blockerInt + 64
      EXIT FOR
    ENDIF
  NEXT wi

  IF cardRank(aiCard(0)) = topBrdR OR cardRank(aiCard(1)) = topBrdR THEN
    blockerInt = blockerInt + 28
  ENDIF

  IF blockerInt > NN_SCALE THEN blockerInt = NN_SCALE
END SUB
SUB DecideAIAction
  LOCAL toCall, effStack, wi, wj, acc, gVal, targetBet, bestAct, canRaise
  LOCAL eqInt, poInt, sprInt, bbLeftInt, drawInt, momInt, bestVal, sizeMult AS FLOAT
  LOCAL dSuit(3), rMsk, cTmp, rBit, kRun

  MATH SET 0, dSuit()
  toCall = pBet - aiBet
  IF toCall < 0 THEN toCall = 0
  effStack = MIN(aiStack, pStack + toCall)
  IF pot + toCall > 0 THEN poInt = (toCall * NN_SCALE) \ (pot + toCall) ELSE poInt = 0
  IF pot > 0 THEN
    sprInt = (effStack * NN_SCALE) \ (pot * 10)
    IF sprInt > NN_SCALE THEN sprInt = NN_SCALE
  ELSE
    sprInt = NN_SCALE
  ENDIF
  bbLeftInt = (effStack * NN_SCALE) \ (bbCur * 25)
  IF bbLeftInt > NN_SCALE THEN bbLeftInt = NN_SCALE
  momInt = INT(momentum * NN_SCALE)

  canRaise = 0
  IF effStack > toCall AND pStack > 0 THEN canRaise = 1

  IF street = 0 THEN
    eqInt = (pfScore52(aiCard(0), aiCard(1)) * NN_SCALE) \ 100
    pfTactIn(0) = EvalPfKAN(0, eqInt)
    IF dealer = 1 THEN pfTactIn(1) = NN_SCALE ELSE pfTactIn(1) = 0
    pfTactIn(2) = EvalPfKAN(1, bbLeftInt)
    pfTactIn(3) = EvalPfKAN(2, poInt)
    pfTactIn(4) = EvalPfKAN(3, (MIN(streetRaises, 3) * NN_SCALE) \ 3)
    pfTactIn(5) = momInt
    pfTactIn(6) = oppState(2)
    pfTactIn(7) = brainState(2)
    pfTactIn(8) = brainState(4)
    pfTactIn(9) = brainState(5)

    pfCtxIn(0) = memState(3)
    pfCtxIn(1) = oppState(0)
    pfCtxIn(2) = oppState(1)
    pfCtxIn(3) = oppState(2)
    pfCtxIn(4) = oppState(3)
    pfCtxIn(5) = brainState(0)
    pfCtxIn(6) = brainState(1)
    pfCtxIn(7) = brainState(2)
    pfCtxIn(8) = brainState(3)
    pfCtxIn(9) = brainState(4)
    pfCtxIn(10) = brainState(5)

    FOR wj = 0 TO 47
      acc = pfBT1(wj)
      FOR wi = 0 TO 9
        acc = acc + pfTactIn(wi) * pfWT1(wj, wi)
      NEXT wi
      acc = FloorDiv(acc, NN_SCALE)
      IF acc < 0 THEN acc = 0
      IF acc > NN_SCALE THEN acc = NN_SCALE

      gVal = pfBF(wj)
      FOR wi = 0 TO 10
        gVal = gVal + pfCtxIn(wi) * pfWF(wj, wi)
      NEXT wi
      gVal = FloorDiv(gVal, NN_SCALE)
      IF gVal < 0 THEN gVal = 0
      IF gVal > NN_SCALE * 2 THEN gVal = NN_SCALE * 2

      acc = (acc * gVal) \ NN_SCALE
      IF acc > NN_SCALE THEN acc = NN_SCALE
      pfH1(wj) = acc
    NEXT wj

    FOR wj = 0 TO 23
      acc = pfBT2(wj)
      FOR wi = 0 TO 47
        acc = acc + pfH1(wi) * pfWT2(wj, wi)
      NEXT wi
      acc = FloorDiv(acc, NN_SCALE)
      IF acc < 0 THEN acc = 0
      IF acc > NN_SCALE THEN acc = NN_SCALE
      pfH2(wj) = acc
    NEXT wj

    FOR wj = 0 TO 3
      acc = pfBO(wj)
      FOR wi = 0 TO 23
        acc = acc + pfH2(wi) * pfWO(wj, wi)
      NEXT wi
      pfOut(wj) = acc
    NEXT wj

    IF toCall = 0 THEN
      bestAct = 1
      bestVal = pfOut(1)
    ELSE
      bestAct = 0
      bestVal = pfOut(0)
      IF pfOut(1) > bestVal THEN bestAct = 1 : bestVal = pfOut(1)
    ENDIF

    IF canRaise = 1 THEN
      IF effStack > toCall + INT(bbCur * 1.5) THEN
        IF pfOut(2) > bestVal THEN bestAct = 2 : bestVal = pfOut(2)
      ENDIF
      IF pfOut(3) > bestVal THEN bestAct = 3 : bestVal = pfOut(3)
    ENDIF

    IF bestAct = 0 THEN
      aiActOut = 0 : aiRaiseAmt = 0 : EXIT SUB
    ELSEIF bestAct = 1 THEN
      aiActOut = 1 : aiRaiseAmt = 0 : EXIT SUB
    ELSEIF bestAct = 2 THEN
      targetBet = MAX(INT(bbCur * 2.5), pBet + INT((pot + toCall) * 0.85))
    ELSE
      targetBet = aiBet + effStack
    ENDIF

    IF targetBet < minRaiseTo AND bestAct <> 3 THEN targetBet = minRaiseTo
    targetBet = ((targetBet + 5) \ 10) * 10
    IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
    aiRaiseAmt = targetBet - aiBet
    IF (effStack - aiRaiseAmt) < (pot + aiRaiseAmt) \ 4 THEN aiRaiseAmt = effStack
    IF aiRaiseAmt > toCall THEN
      aiActOut = 2
    ELSE
      aiActOut = 1
      aiRaiseAmt = 0
    ENDIF
    EXIT SUB
  ENDIF

  drawInt = 0
  IF street = 1 OR street = 2 THEN
    rMsk = 0
    FOR wi = 0 TO 1
      cTmp = aiCard(wi)
      dSuit(cardSuit(cTmp)) = dSuit(cardSuit(cTmp)) + 1
      rMsk = rMsk OR cardBit(cTmp)
    NEXT wi
    FOR wi = 0 TO boardCnt - 1
      cTmp = board(wi)
      dSuit(cardSuit(cTmp)) = dSuit(cardSuit(cTmp)) + 1
      rMsk = rMsk OR cardBit(cTmp)
    NEXT wi
    IF dSuit(0) = 4 OR dSuit(1) = 4 OR dSuit(2) = 4 OR dSuit(3) = 4 THEN drawInt = 20
    rMsk = (rMsk << 1) OR ((rMsk >> 12) AND 1)
    FOR wi = 0 TO 9
      rBit = (rMsk >> wi) AND 31
      kRun = (rBit AND 1) + ((rBit >> 1) AND 1) + ((rBit >> 2) AND 1) + ((rBit >> 3) AND 1) + ((rBit >> 4) AND 1)
      IF kRun = 4 THEN
        drawInt = drawInt + 15
        EXIT FOR
      ENDIF
    NEXT wi
  ENDIF

  CalcBlockerScore
  eqInt = INT(CalcMonteCarloEquity() * NN_SCALE)

  postTactIn(0) = EvalKAN(0, eqInt)
  postTactIn(1) = EvalKAN(1, blockerInt)
  postTactIn(2) = EvalKAN(2, wetInt)
  postTactIn(3) = EvalKAN(3, poInt)
  postTactIn(4) = EvalKAN(4, sprInt)
  postTactIn(5) = drawInt
  postTactIn(6) = (street * NN_SCALE) \ 3
  IF pfAggressor = 1 THEN postTactIn(7) = NN_SCALE ELSE postTactIn(7) = 0
  postTactIn(8) = (MIN(streetRaises, 3) * NN_SCALE) \ 3
  postTactIn(9) = momInt
  IF dealer = 1 THEN postTactIn(10) = NN_SCALE ELSE postTactIn(10) = 0
  postTactIn(11) = oppState(1)
  postTactIn(12) = oppState(2)
  postTactIn(13) = memState(2)
  postTactIn(14) = brainState(2)
  postTactIn(15) = brainState(5)

  postCtxIn(0) = oppState(0)
  postCtxIn(1) = oppState(1)
  postCtxIn(2) = oppState(2)
  postCtxIn(3) = oppState(3)
  postCtxIn(4) = memState(0)
  postCtxIn(5) = memState(1)
  postCtxIn(6) = memState(2)
  postCtxIn(7) = memState(3)
  postCtxIn(8) = brainState(0)
  postCtxIn(9) = brainState(1)
  postCtxIn(10) = brainState(2)
  postCtxIn(11) = brainState(3)
  postCtxIn(12) = brainState(4)
  postCtxIn(13) = brainState(5)

  FOR wj = 0 TO 47
    acc = postBT1(wj)
    FOR wi = 0 TO 15
      acc = acc + postTactIn(wi) * postWT1(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE

    gVal = postBF(wj)
    FOR wi = 0 TO 13
      gVal = gVal + postCtxIn(wi) * postWF(wj, wi)
    NEXT wi
    gVal = FloorDiv(gVal, NN_SCALE)
    IF gVal < 0 THEN gVal = 0
    IF gVal > NN_SCALE * 2 THEN gVal = NN_SCALE * 2

    acc = (acc * gVal) \ NN_SCALE
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH1(wj) = acc
  NEXT wj

  FOR wj = 0 TO 23
    acc = postBT2(wj)
    FOR wi = 0 TO 47
      acc = acc + postH1(wi) * postWT2(wj, wi)
    NEXT wi
    acc = FloorDiv(acc, NN_SCALE)
    IF acc < 0 THEN acc = 0
    IF acc > NN_SCALE THEN acc = NN_SCALE
    postH2(wj) = acc
  NEXT wj

  FOR wj = 0 TO 3
    acc = postBO(wj)
    FOR wi = 0 TO 23
      acc = acc + postH2(wi) * postWO(wj, wi)
    NEXT wi
    postOut(wj) = acc
  NEXT wj

  IF toCall = 0 THEN
    bestAct = 1
    bestVal = postOut(1)
  ELSE
    bestAct = 0
    bestVal = postOut(0)
    IF postOut(1) > bestVal THEN bestAct = 1 : bestVal = postOut(1)
  ENDIF

  IF canRaise = 1 THEN
    IF postOut(2) > bestVal THEN bestAct = 2 : bestVal = postOut(2)
    IF postOut(3) > bestVal THEN bestAct = 3 : bestVal = postOut(3)
  ENDIF

  IF bestAct = 0 THEN
    aiActOut = 0 : aiRaiseAmt = 0 : EXIT SUB
  ELSEIF bestAct = 1 THEN
    aiActOut = 1 : aiRaiseAmt = 0 : EXIT SUB
  ELSEIF bestAct = 2 THEN
    IF toCall = 0 THEN
      sizeMult = 0.45 + (wetInt / 128.0) * 0.15
      IF eqInt < 82 AND wetInt < 55 THEN
        sizeMult = sizeMult - (brainState(5) / 128.0) * 0.15
      ENDIF
      targetBet = INT(pot * sizeMult)
    ELSE
      targetBet = pBet * 2 + INT((pot + toCall) * 0.25)
    ENDIF
  ELSE
    sizeMult = 1.05
    IF street = 3 AND toCall = 0 AND (eqInt > 96 OR blockerInt > 70) THEN sizeMult = 1.30
    targetBet = pBet + INT((pot + toCall) * sizeMult)
  ENDIF

  IF targetBet < minRaiseTo AND bestAct <> 3 THEN targetBet = minRaiseTo
  targetBet = ((targetBet + 5) \ 10) * 10
  IF targetBet > aiBet + effStack THEN targetBet = aiBet + effStack
  aiRaiseAmt = targetBet - aiBet
  IF (effStack - aiRaiseAmt) < (pot + aiRaiseAmt) \ 4 THEN aiRaiseAmt = effStack
  IF aiRaiseAmt > toCall THEN
    aiActOut = 2
  ELSE
    aiActOut = 1
    aiRaiseAmt = 0
  ENDIF
END SUB
SUB DrawCard(cx, cy, cVal, faceUp)
  LOCAL cr, cs, ccol, bgCol, rStr$ LENGTH 4

  RBOX cx, cy, 36, 48, 4, ColrBright, ColrBG

  IF faceUp = 0 THEN
    RBOX cx + 3, cy + 3, 30, 42, 2, ColrDim, ColrPanel
    BOX cx + 6, cy + 6, 24, 36, 1, ColrDim
    LINE cx + 18, cy + 10, cx + 26, cy + 24, 1, ColrMid
    LINE cx + 26, cy + 24, cx + 18, cy + 38, 1, ColrMid
    LINE cx + 18, cy + 38, cx + 10, cy + 24, 1, ColrMid
    LINE cx + 10, cy + 24, cx + 18, cy + 10, 1, ColrMid
    CIRCLE cx + 18, cy + 24, 2, 1, 1, ColrBright, ColrBright
    EXIT SUB
  ENDIF

  RBOX cx + 1, cy + 1, 34, 46, 3, ColrPanel, ColrPanel
  cr = cardRank(cVal)
  cs = cardSuit(cVal)

  SELECT CASE cr
    CASE 10 : rStr$ = "10"
    CASE 11 : rStr$ = "J"
    CASE 12 : rStr$ = "Q"
    CASE 13 : rStr$ = "K"
    CASE 14 : rStr$ = "A"
    CASE ELSE : rStr$ = STR$(cr)
  END SELECT

  IF cs = 0 OR cs = 1 THEN
    ccol = ColrBright
  ELSE
    ccol = ColrErrFg
  ENDIF
  bgCol = ColrPanel

  TEXT cx + 4, cy + 4, rStr$, "LT", 1, 1, ccol, bgCol
  TEXT cx + 32, cy + 44, rStr$, "RB", 1, 1, ccol, bgCol

  DrawSuitIcon cx + 8, cy + 17, cs, ccol, 0
  DrawSuitIcon cx + 18, cy + 25, cs, ccol, 1
END SUB

SUB DrawSuitIcon(sx, sy, sId, scol, isLarge)
  IF isLarge = 0 THEN
    SELECT CASE sId
      CASE 0
        PIXEL sx, sy - 3, scol
        LINE sx - 1, sy - 2, sx + 1, sy - 2, 1, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        PIXEL sx - 1, sy + 1, scol : PIXEL sx + 1, sy + 1, scol
        LINE sx - 1, sy + 2, sx + 1, sy + 2, 1, scol
      CASE 1
        LINE sx - 1, sy - 3, sx + 1, sy - 3, 1, scol
        PIXEL sx, sy - 2, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        PIXEL sx, sy + 1, scol
        LINE sx - 1, sy + 2, sx + 1, sy + 2, 1, scol
      CASE 2
        PIXEL sx - 1, sy - 2, scol : PIXEL sx + 1, sy - 2, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        LINE sx - 1, sy + 1, sx + 1, sy + 1, 1, scol
        PIXEL sx, sy + 2, scol
      CASE 3
        PIXEL sx, sy - 3, scol
        LINE sx - 1, sy - 2, sx + 1, sy - 2, 1, scol
        LINE sx - 2, sy - 1, sx + 2, sy - 1, 1, scol
        LINE sx - 2, sy, sx + 2, sy, 1, scol
        LINE sx - 1, sy + 1, sx + 1, sy + 1, 1, scol
        PIXEL sx, sy + 2, scol
    END SELECT
  ELSE
    SELECT CASE sId
      CASE 0
        PIXEL sx, sy - 6, scol
        LINE sx - 1, sy - 5, sx + 1, sy - 5, 1, scol
        LINE sx - 2, sy - 4, sx + 2, sy - 4, 1, scol
        LINE sx - 3, sy - 3, sx + 3, sy - 3, 1, scol
        LINE sx - 4, sy - 2, sx + 4, sy - 2, 1, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 5, sy, sx + 5, sy, 1, scol
        LINE sx - 5, sy + 1, sx + 5, sy + 1, 1, scol
        LINE sx - 4, sy + 2, sx - 1, sy + 2, 1, scol : LINE sx + 1, sy + 2, sx + 4, sy + 2, 1, scol
        PIXEL sx, sy + 2, scol
        LINE sx - 3, sy + 3, sx - 2, sy + 3, 1, scol : LINE sx + 2, sy + 3, sx + 3, sy + 3, 1, scol
        PIXEL sx, sy + 3, scol
        LINE sx - 1, sy + 4, sx + 1, sy + 4, 1, scol
        LINE sx - 2, sy + 5, sx + 2, sy + 5, 1, scol
        LINE sx - 3, sy + 6, sx + 3, sy + 6, 1, scol
      CASE 1
        LINE sx - 1, sy - 6, sx + 1, sy - 6, 1, scol
        LINE sx - 2, sy - 5, sx + 2, sy - 5, 1, scol
        LINE sx - 2, sy - 4, sx + 2, sy - 4, 1, scol
        LINE sx - 1, sy - 3, sx + 1, sy - 3, 1, scol
        LINE sx - 4, sy - 2, sx - 2, sy - 2, 1, scol : LINE sx + 2, sy - 2, sx + 4, sy - 2, 1, scol
        PIXEL sx, sy - 2, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 5, sy, sx + 5, sy, 1, scol
        LINE sx - 5, sy + 1, sx + 5, sy + 1, 1, scol
        LINE sx - 4, sy + 2, sx - 2, sy + 2, 1, scol : LINE sx + 2, sy + 2, sx + 4, sy + 2, 1, scol
        PIXEL sx, sy + 2, scol
        PIXEL sx, sy + 3, scol
        LINE sx - 1, sy + 4, sx + 1, sy + 4, 1, scol
        LINE sx - 2, sy + 5, sx + 2, sy + 5, 1, scol
        LINE sx - 3, sy + 6, sx + 3, sy + 6, 1, scol
      CASE 2
        LINE sx - 3, sy - 5, sx - 2, sy - 5, 1, scol : LINE sx + 2, sy - 5, sx + 3, sy - 5, 1, scol
        LINE sx - 4, sy - 4, sx - 1, sy - 4, 1, scol : LINE sx + 1, sy - 4, sx + 4, sy - 4, 1, scol
        LINE sx - 5, sy - 3, sx + 5, sy - 3, 1, scol
        LINE sx - 5, sy - 2, sx + 5, sy - 2, 1, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 4, sy, sx + 4, sy, 1, scol
        LINE sx - 3, sy + 1, sx + 3, sy + 1, 1, scol
        LINE sx - 2, sy + 2, sx + 2, sy + 2, 1, scol
        LINE sx - 1, sy + 3, sx + 1, sy + 3, 1, scol
        PIXEL sx, sy + 4, scol
      CASE 3
        PIXEL sx, sy - 6, scol
        LINE sx - 1, sy - 5, sx + 1, sy - 5, 1, scol
        LINE sx - 2, sy - 4, sx + 2, sy - 4, 1, scol
        LINE sx - 3, sy - 3, sx + 3, sy - 3, 1, scol
        LINE sx - 4, sy - 2, sx + 4, sy - 2, 1, scol
        LINE sx - 5, sy - 1, sx + 5, sy - 1, 1, scol
        LINE sx - 5, sy, sx + 5, sy, 1, scol
        LINE sx - 4, sy + 1, sx + 4, sy + 1, 1, scol
        LINE sx - 3, sy + 2, sx + 3, sy + 2, 1, scol
        LINE sx - 2, sy + 3, sx + 2, sy + 3, 1, scol
        LINE sx - 1, sy + 4, sx + 1, sy + 4, 1, scol
        PIXEL sx, sy + 5, scol
    END SELECT
  ENDIF
END SUB

SUB DrawStatusBar(statusMsg$)
  RBOX 6, 282, 308, 32, 5, ColrBright, ColrPanel
  TEXT 160, 298, statusMsg$, "CM", 1, 1, ColrBright, ColrPanel
END SUB

SUB DrawTable(showAI, statusMsg$, pVis, aiVis)
  LOCAL ti, tsc AS FLOAT
  CLS ColrBG
  BOX 0, 0, 320, 320, 1, ColrDim, ColrBG
  BOX 0, 0, 320, 18, 0, ColrMid, ColrMid
  TEXT 8, 9, "> PICOCALC_PKR // GAME.SYS", "LM", 1, 1, ColrBG, ColrMid
  TEXT 312, 9, "[ESC] EXIT", "RM", 1, 1, ColrBG, ColrMid

  RBOX 6, 22, 308, 56, 5, ColrDim, ColrPanel
  TEXT 14, 32, "AI_BOT", "LM", 1, 1, ColrErrFg, ColrPanel
  IF dealer = 1 THEN
    CIRCLE 72, 32, 8, 1, 1, ColrBright, ColrBG
    CIRCLE 72, 32, 6, 1, 1, ColrMid
    TEXT 72, 32, "D", "CM", 1, 1, ColrBright, ColrBG
  ENDIF
  TEXT 14, 48, "STK: $" + STR$(aiStack), "LM", 1, 1, ColrBright, ColrPanel
  IF aiBet > 0 THEN TEXT 14, 64, "BET: $" + STR$(aiBet), "LM", 1, 1, ColrMid, ColrPanel

  IF aiVis >= 1 THEN DrawCard 228, 26, aiCard(0), showAI ELSE RBOX 228, 26, 36, 48, 4, ColrDim, ColrBG
  IF aiVis >= 2 THEN DrawCard 270, 26, aiCard(1), showAI ELSE RBOX 270, 26, 36, 48, 4, ColrDim, ColrBG

  RBOX 6, 82, 308, 76, 14, ColrMid, ColrPanel
  RBOX 10, 85, 300, 70, 11, ColrDim, ColrBG
  TEXT 160, 93, "POT:$" + STR$(pot) + " [L" + STR$(blindLvl) + " " + STR$(sbCur) + "/" + STR$(bbCur) + " #" + STR$(handNum) + "]", "CM", 1, 1, ColrBright, ColrBG

  RBOX 16, 103, 36, 48, 4, ColrMid, ColrPanel
  RBOX 19, 106, 30, 42, 2, ColrDim, ColrBG
  LINE 27, 112, 41, 142, 1, ColrDim
  LINE 41, 112, 27, 142, 1, ColrDim

  FOR ti = 0 TO 4
    IF ti < boardCnt THEN
      DrawCard 64 + ti * 41, 103, board(ti), 1
    ELSE
      RBOX 64 + ti * 41, 103, 36, 48, 4, ColrDim, ColrBG
    ENDIF
  NEXT ti

  RBOX 6, 162, 308, 56, 5, ColrDim, ColrPanel
  TEXT 14, 172, "PLAYER", "LM", 1, 1, ColrBright, ColrPanel
  IF dealer = 0 THEN
    CIRCLE 72, 172, 8, 1, 1, ColrBright, ColrBG
    CIRCLE 72, 172, 6, 1, 1, ColrMid
    TEXT 72, 172, "D", "CM", 1, 1, ColrBright, ColrBG
  ENDIF
  TEXT 14, 188, "STK: $" + STR$(pStack), "LM", 1, 1, ColrBright, ColrPanel
  IF pBet > 0 THEN TEXT 14, 204, "BET: $" + STR$(pBet), "LM", 1, 1, ColrMid, ColrPanel

  IF pVis >= 1 THEN DrawCard 228, 166, pCard(0), 1 ELSE RBOX 228, 166, 36, 48, 4, ColrDim, ColrBG
  IF pVis >= 2 THEN DrawCard 270, 166, pCard(1), 1 ELSE RBOX 270, 166, 36, 48, 4, ColrDim, ColrBG

  RBOX 118, 166, 102, 28, 3, ColrDim, ColrBG
  TEXT 169, 173, "HAND", "CM", 1, 1, ColrMid, ColrBG
  IF pVis >= 2 THEN
    IF cachedBoardCnt <> boardCnt THEN
      EvalHand pCard(0), pCard(1), boardCnt, tsc, cachedHand$
      cachedBoardCnt = boardCnt
    ENDIF
    TEXT 169, 185, cachedHand$, "CM", 1, 1, ColrBright, ColrBG
  ELSE
    TEXT 169, 185, "...", "CM", 1, 1, ColrDim, ColrBG
  ENDIF

  RBOX 6, 222, 308, 56, 4, ColrDim, ColrBG
  FOR ti = 0 TO 3
    TEXT 12, 229 + ti * 12, logLine$(ti), "LT", 1, 1, ColrMid, ColrBG
  NEXT ti

  DrawStatusBar statusMsg$
END SUB

SUB DealAnim(targetX, targetY, statusMsg$, pVis, aiVis)
  LOCAL animI, cx, cy
  PlaySfx 0
  FOR animI = 1 TO 3
    cx = 16 + ((targetX - 16) * animI) \ 3
    cy = 103 + ((targetY - 103) * animI) \ 3
    DrawTable 0, statusMsg$, pVis, aiVis
    DrawCard cx, cy, 0, 0
    FRAMEBUFFER COPY F, N
    PAUSE 6
  NEXT animI
END SUB

SUB FlipCardAnim(tx, ty, cVal, statusMsg$)
  LOCAL wStep, wCur, xCur
  PlaySfx 0
  FOR wStep = 2 TO 1 STEP -1
    wCur = wStep * 12
    xCur = tx + (36 - wCur) \ 2
    DrawTable 0, statusMsg$, 2, 2
    RBOX xCur, ty, wCur, 48, 3, ColrBright, ColrPanel
    FRAMEBUFFER COPY F, N
    PAUSE 5
  NEXT wStep
  FOR wStep = 1 TO 3
    wCur = wStep * 12
    xCur = tx + (36 - wCur) \ 2
    DrawTable 0, statusMsg$, 2, 2
    IF wStep < 3 THEN
      RBOX xCur, ty, wCur, 48, 3, ColrBright, ColrPanel
    ELSE
      DrawCard tx, ty, cVal, 1
    ENDIF
    FRAMEBUFFER COPY F, N
    PAUSE 5
  NEXT wStep
END SUB
SUB PlayerTurn(finFlag)
  LOCAL callVal, canBet, keyCh$ LENGTH 8, keyCode, betVal, addVal, betMode, maxBetTo
  LOCAL facedInt, btpInt, betNormInt, actCodeInt
  IF pStack = 0 THEN EXIT SUB
  callVal = aiBet - pBet
  IF callVal < 0 THEN callVal = 0
  IF callVal > pStack THEN callVal = pStack

  IF callVal > 0 THEN
    facedInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
  ELSE
    facedInt = 0
  ENDIF
  
  canBet = 0
  IF pStack > callVal AND aiStack > 0 THEN canBet = 1

  maxBetTo = MIN(pBet + pStack, aiBet + aiStack)
  betVal = minRaiseTo
  IF betVal > maxBetTo THEN betVal = maxBetTo
  betMode = 0

  IF callVal = 0 THEN
    IF canBet = 1 THEN DrawTable 0, "[C] CHECK   [R] BET", 2, 2 ELSE DrawTable 0, "[C] CHECK", 2, 2
  ELSE
    IF canBet = 1 THEN
      DrawTable 0, "[F] FOLD  [C] CALL $" + STR$(callVal) + "  [R] RAISE", 2, 2
    ELSE
      DrawTable 0, "[F] FOLD  [C] CALL $" + STR$(callVal), 2, 2
    ENDIF
  ENDIF
  FRAMEBUFFER COPY F, N

  DO
    DO : keyCh$ = INKEY$ : PAUSE 15 : LOOP WHILE keyCh$ = ""
    keyCode = ASC(keyCh$)

    IF betMode = 0 THEN
      IF keyCode = 27 THEN
        ExitGame
      ELSEIF (keyCh$ = "f" OR keyCh$ = "F") AND callVal > 0 THEN
        PlaySfx 3
        AddLog "PLAYER folds."
        styleShock = (oppState(1) * 3) \ 10
        UpdateProfiler 0, 0, facedInt, 0
        UpdateMemory 0, 0, 0, 0, 0
        UpdateBrain
        aiStack = aiStack + pot
        pot = 0
        finFlag = 2
        EXIT SUB
      ELSEIF keyCh$ = "c" OR keyCh$ = "C" OR keyCh$ = " " OR keyCode = 13 THEN
        IF callVal = 0 THEN
          PlaySfx 2
          AddLog "PLAYER checks."
          styleShock = MAX(0, oppState(1) - 83)
          UpdateProfiler 32, 0, 0, 0
          UpdateMemory 0, 42, 0, 0, 0
          UpdateBrain
        ELSE
          btpInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot + callVal))
          betNormInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot * 2))
          styleShock = MAX(0, oppState(1) - 83)
          UpdateProfiler 51, btpInt, facedInt, 0
          UpdateMemory 0, 42, betNormInt, 0, 0
          UpdateBrain
          PlaySfx 1
          pStack = pStack - callVal
          pBet = pBet + callVal
          pot = pot + callVal
          AddLog "PLAYER calls $" + STR$(callVal) + "."
        ENDIF
        EXIT SUB
      ELSEIF (keyCh$ = "r" OR keyCh$ = "R") AND canBet = 1 THEN
        PlaySfx 2
        betMode = 1
        DrawStatusBar "TO $" + STR$(betVal) + " [W/S]+- [ENTER] [ESC]"
        FRAMEBUFFER COPY F, N
      ENDIF
    ELSE
      IF keyCode = 27 OR keyCh$ = "f" OR keyCh$ = "F" THEN
        PlaySfx 2
        betMode = 0
        IF callVal = 0 THEN
          DrawStatusBar "[C] CHECK   [R] BET"
        ELSE
          DrawStatusBar "[F] FOLD  [C] CALL $" + STR$(callVal) + "  [R] RAISE"
        ENDIF
        FRAMEBUFFER COPY F, N
      ELSEIF keyCh$ = "s" OR keyCh$ = "S" OR keyCode = 129 THEN
        betVal = betVal - raiseStep
        IF betVal < MIN(minRaiseTo, maxBetTo) THEN betVal = MIN(minRaiseTo, maxBetTo)
        PlaySfx 2
        DrawStatusBar "TO $" + STR$(betVal) + " [W/S]+- [ENTER] [ESC]"
        FRAMEBUFFER COPY F, N
      ELSEIF keyCh$ = "w" OR keyCh$ = "W" OR keyCode = 128 THEN
        betVal = betVal + raiseStep
        IF betVal > maxBetTo THEN betVal = maxBetTo
        PlaySfx 2
        DrawStatusBar "TO $" + STR$(betVal) + " [W/S]+- [ENTER] [ESC]"
        FRAMEBUFFER COPY F, N
      ELSEIF keyCode = 13 OR keyCh$ = " " THEN
        addVal = betVal - pBet
        IF addVal > pStack THEN addVal = pStack
        btpInt = MIN(NN_SCALE, (addVal * NN_SCALE) \ MAX(1, pot + addVal))
        betNormInt = MIN(NN_SCALE, (addVal * NN_SCALE) \ MAX(1, pot * 2))
        IF betNormInt >= 74 THEN actCodeInt = NN_SCALE ELSE actCodeInt = 96

        styleShock = MIN(NN_SCALE, MAX(0, ((oppState(0) - 58) * 14) \ 10 + ((64 - oppState(1)) * 6) \ 10))
        IF memState(1) > 80 OR memState(2) < 60 OR betNormInt > 74 THEN
          memShock = MAX(memShock, MIN(NN_SCALE, 70 + (betNormInt \ 2)))
        ENDIF
        UpdateProfiler actCodeInt, btpInt, facedInt, 0
        UpdateMemory 0, actCodeInt, betNormInt, 0, 0
        UpdateBrain
        pStack = pStack - addVal
        pBet = pBet + addVal
        pot = pot + addVal
        raiseStep = MAX(raiseStep, pBet - aiBet)
        minRaiseTo = pBet + raiseStep
        streetRaises = streetRaises + 1
        pBarrels = pBarrels + 1
        IF street = 0 THEN pfAggressor = 0
        PlaySfx 1
        AddLog "PLAYER raises to $" + STR$(pBet) + "."
        EXIT SUB
      ENDIF
    ENDIF
  LOOP
END SUB

SUB AITurn(finFlag)
  LOCAL callVal, maxAiAdd, betNormInt, actCodeInt
  IF aiStack = 0 THEN EXIT SUB
  DrawStatusBar "AI_BOT THINKING..."
  FRAMEBUFFER COPY F, N

  callVal = pBet - aiBet
  IF callVal < 0 THEN callVal = 0
  IF callVal > aiStack THEN callVal = aiStack

  IF isNewHandFlag = NN_SCALE OR (street > 0 AND pBet = 0) THEN
    UpdateBrain
  ENDIF

  aiActOut = 0 : aiRaiseAmt = 0
  DecideAIAction

  IF street = 0 THEN PAUSE 160

  maxAiAdd = MIN(aiStack, (pBet + pStack) - aiBet)

  IF aiActOut = 0 AND callVal > 0 THEN
    UpdateMemory NN_SCALE, 0, 0, 0, 0
    PlaySfx 3
    AddLog "AI_BOT folds."
    pStack = pStack + pot
    pot = 0
    finFlag = 2
  ELSEIF aiActOut = 2 AND aiRaiseAmt > callVal AND maxAiAdd > callVal THEN
    IF aiRaiseAmt > maxAiAdd THEN aiRaiseAmt = maxAiAdd
    betNormInt = MIN(NN_SCALE, (aiRaiseAmt * NN_SCALE) \ MAX(1, pot * 2))
    IF betNormInt >= 74 THEN actCodeInt = NN_SCALE ELSE actCodeInt = 96
    aiStack = aiStack - aiRaiseAmt
    aiBet = aiBet + aiRaiseAmt
    pot = pot + aiRaiseAmt
    raiseStep = MAX(raiseStep, aiBet - pBet)
    minRaiseTo = aiBet + raiseStep
    streetRaises = streetRaises + 1
    aiBarrels = aiBarrels + 1
    UpdateMemory NN_SCALE, actCodeInt, betNormInt, 0, 0
    IF street = 0 THEN pfAggressor = 1
    PlaySfx 1
    AddLog "AI_BOT raises to $" + STR$(aiBet) + "."
  ELSE
    betNormInt = MIN(NN_SCALE, (callVal * NN_SCALE) \ MAX(1, pot * 2))
    UpdateMemory NN_SCALE, 42, betNormInt, 0, 0
    IF callVal = 0 THEN
      PlaySfx 2
      AddLog "AI_BOT checks."
    ELSE
      PlaySfx 1
      aiStack = aiStack - callVal
      aiBet = aiBet + callVal
      pot = pot + callVal
      AddLog "AI_BOT calls $" + STR$(callVal) + "."
    ENDIF
  ENDIF
END SUB
SUB RunBettingRound(stFlag)
  LOCAL movesCnt, diffBet
  IF pStack = 0 AND aiStack = 0 THEN EXIT SUB
  IF pStack = 0 AND aiBet >= pBet THEN EXIT SUB
  IF aiStack = 0 AND pBet >= aiBet THEN EXIT SUB

  movesCnt = 0

  DO
    IF curTurn = 0 THEN
      PlayerTurn stFlag
      IF stFlag = 2 THEN EXIT SUB
      curTurn = 1
    ELSE
      AITurn stFlag
      IF stFlag = 2 THEN EXIT SUB
      curTurn = 0
    ENDIF

    movesCnt = movesCnt + 1

    IF pBet = aiBet AND movesCnt >= 2 THEN EXIT DO
    IF pStack = 0 AND aiBet >= pBet THEN EXIT DO
    IF aiStack = 0 AND pBet >= aiBet THEN EXIT DO
  LOOP

  IF pBet > aiBet THEN
    diffBet = pBet - aiBet
    pStack = pStack + diffBet
    pot = pot - diffBet
    pBet = aiBet
  ELSEIF aiBet > pBet THEN
    diffBet = aiBet - pBet
    aiStack = aiStack + diffBet
    pot = pot - diffBet
    aiBet = pBet
  ENDIF
END SUB

SUB WaitHandEnd
  LOCAL codeKey, keyPress$ LENGTH 8
  DO
    keyPress$ = INKEY$
    IF keyPress$ <> "" THEN
      codeKey = ASC(keyPress$)
      IF codeKey = 27 THEN ExitGame
      IF keyPress$ = " " OR codeKey = 13 THEN EXIT DO
    ENDIF
    PAUSE 15
  LOOP
  dealer = 1 - dealer
END SUB

SUB UpdateBlindLevel
  LOCAL newLvl
  newLvl = ((handNum - 1) \ HANDS_PER_LVL) + 1
  IF newLvl > 7 THEN newLvl = 7
  IF newLvl <> blindLvl THEN
    blindLvl = newLvl
    SELECT CASE blindLvl
      CASE 1 : sbCur = 10  : bbCur = 20
      CASE 2 : sbCur = 15  : bbCur = 30
      CASE 3 : sbCur = 25  : bbCur = 50
      CASE 4 : sbCur = 40  : bbCur = 80
      CASE 5 : sbCur = 60  : bbCur = 120
      CASE 6 : sbCur = 100 : bbCur = 200
      CASE 7 : sbCur = 150 : bbCur = 300
    END SELECT
    IF handNum > 1 THEN
      PlaySfx 1
      AddLog "*** BLINDS UP: $" + STR$(sbCur) + "/$" + STR$(bbCur) + " (LVL " + STR$(blindLvl) + ") ***"
    ENDIF
  ENDIF
END SUB

SUB PlayHand
  LOCAL stFlag, bi, newC, startAiStack, sdStrInt, aiStrInt, sdBluffInt, sdNutsInt
  LOCAL nameP$ LENGTH 20, nameAi$ LENGTH 20, scoreP AS FLOAT, scoreAi AS FLOAT
  LOCAL handDelta AS FLOAT

  startAiStack = aiStack
  handNum = handNum + 1
  UpdateBlindLevel
  ShuffleDeck
  boardCnt = 0
  cachedBoardCnt = -1
  pBet = 0 : aiBet = 0 : pot = 0
  street = 0
  raiseStep = bbCur
  minRaiseTo = bbCur * 2
  pfAggressor = -1
  streetRaises = 0
  styleShock = 0
  memShock = 0
  aiBarrels = 0
  pBarrels = 0
  prevWetInt = 15
  wetInt = 15
  wetDelta = 0
  isNewHandFlag = NN_SCALE

  IF dealer = 0 THEN
    pBet = MIN(sbCur, pStack) : pStack = pStack - pBet
    aiBet = MIN(bbCur, aiStack) : aiStack = aiStack - aiBet
    AddLog "Hand #" + STR$(handNum) + ": PLAYER SB $" + STR$(pBet) + ", AI BB $" + STR$(aiBet)
    curTurn = 0
  ELSE
    aiBet = MIN(sbCur, aiStack) : aiStack = aiStack - aiBet
    pBet = MIN(bbCur, pStack)   : pStack = pStack - pBet
    AddLog "Hand #" + STR$(handNum) + ": AI SB $" + STR$(aiBet) + ", PLAYER BB $" + STR$(pBet)
    curTurn = 1
  ENDIF
  pot = pBet + aiBet
  PlaySfx 1

  DrawTable 0, "DEALING CARDS...", 0, 0
  FRAMEBUFFER COPY F, N

  pCard(0) = TakeCard()
  DealAnim 228, 166, "DEALING CARDS...", 0, 0
  aiCard(0) = TakeCard()
  DealAnim 228, 26, "DEALING CARDS...", 1, 0
  pCard(1) = TakeCard()
  DealAnim 270, 166, "DEALING CARDS...", 1, 1
  aiCard(1) = TakeCard()
  DealAnim 270, 26, "DEALING CARDS...", 2, 1

  DrawTable 0, "PREFLOP", 2, 2
  FRAMEBUFFER COPY F, N

  stFlag = 0
  RunBettingRound stFlag

  IF stFlag <> 2 THEN
    street = 1
    pBet = 0 : aiBet = 0 : raiseStep = bbCur : minRaiseTo = bbCur : streetRaises = 0
    curTurn = 1 - dealer
    AddLog "--- FLOP ---"
    FOR bi = 0 TO 2
      DealAnim 64 + bi * 41, 103, "DEALING FLOP...", 2, 2
      newC = TakeCard()
      FlipCardAnim 64 + bi * 41, 103, newC, "DEALING FLOP..."
      board(bi) = newC
      boardCnt = bi + 1
    NEXT bi
    CalcBoardWetness
    RunBettingRound stFlag
  ENDIF

  IF stFlag <> 2 THEN
    street = 2
    pBet = 0 : aiBet = 0 : raiseStep = bbCur : minRaiseTo = bbCur : streetRaises = 0
    curTurn = 1 - dealer
    AddLog "--- TURN ---"
    DealAnim 64 + 3 * 41, 103, "DEALING TURN...", 2, 2
    newC = TakeCard()
    FlipCardAnim 64 + 3 * 41, 103, newC, "DEALING TURN..."
    board(3) = newC
    boardCnt = 4
    CalcBoardWetness
    RunBettingRound stFlag
  ENDIF

  IF stFlag <> 2 THEN
    street = 3
    pBet = 0 : aiBet = 0 : raiseStep = bbCur : minRaiseTo = bbCur : streetRaises = 0
    curTurn = 1 - dealer
    AddLog "--- RIVER ---"
    DealAnim 64 + 4 * 41, 103, "DEALING RIVER...", 2, 2
    newC = TakeCard()
    FlipCardAnim 64 + 4 * 41, 103, newC, "DEALING RIVER..."
    board(4) = newC
    boardCnt = 5
    CalcBoardWetness
    RunBettingRound stFlag
  ENDIF

  IF stFlag = 2 THEN
    DrawTable 0, "HAND COMPLETE. [SPACE] FOR NEXT", 2, 2
    FRAMEBUFFER COPY F, N
    handDelta = (aiStack - startAiStack) / (bbCur * 10.0)
    momentum = MIN(1.0, MAX(-1.0, momentum * 0.65 + handDelta * 0.35))
    WaitHandEnd
    EXIT SUB
  ENDIF

  EvalHand pCard(0), pCard(1), 5, scoreP, nameP$
  EvalHand aiCard(0), aiCard(1), 5, scoreAi, nameAi$

  sdStrInt = MIN(NN_SCALE, MAX(1, INT(scoreP / 55000.0)))
  aiStrInt = MIN(NN_SCALE, INT(scoreAi / 55000.0))
  UpdateProfiler 64, 0, 0, sdStrInt

  IF pBarrels >= 2 THEN
    sdBluffInt = 0 : sdNutsInt = 0
    IF sdStrInt < 35 THEN sdBluffInt = NN_SCALE
    IF sdStrInt > 65 THEN sdNutsInt = NN_SCALE
    UpdateMemory 0, 96, 64, sdBluffInt, sdNutsInt
  ENDIF

  sdBluffInt = 0 : sdNutsInt = 0
  IF aiBarrels >= 2 AND aiStrInt < 35 AND scoreP > scoreAi THEN
    sdBluffInt = NN_SCALE
  ELSEIF aiBarrels >= 2 AND aiStrInt > 65 THEN
    sdNutsInt = NN_SCALE
  ENDIF
  UpdateMemory NN_SCALE, 96, 64, sdBluffInt, sdNutsInt
  UpdateBrain

  IF scoreP > scoreAi THEN
    pStack = pStack + pot
    PlaySfx 4
    AddLog "SHOWDOWN: PLAYER wins $" + STR$(pot) + " (" + nameP$ + ")"
    DrawTable 1, "WIN $" + STR$(pot) + " (" + nameP$ + ") [SPACE]", 2, 2
  ELSEIF scoreAi > scoreP THEN
    aiStack = aiStack + pot
    PlaySfx 5
    AddLog "SHOWDOWN: AI wins $" + STR$(pot) + " (" + nameAi$ + ")"
    DrawTable 1, "AI WINS $" + STR$(pot) + " (" + nameAi$ + ") [SPACE]", 2, 2
  ELSE
    pStack = pStack + pot \ 2
    aiStack = aiStack + (pot - pot \ 2)
    PlaySfx 2
    AddLog "SHOWDOWN: SPLIT POT (" + nameP$ + ")"
    DrawTable 1, "SPLIT (" + nameP$ + ") [SPACE]", 2, 2
  ENDIF
  FRAMEBUFFER COPY F, N
  pot = 0
  handDelta = (aiStack - startAiStack) / (bbCur * 10.0)
  momentum = MIN(1.0, MAX(-1.0, momentum * 0.65 + handDelta * 0.35))
  WaitHandEnd
END SUB

DO
  pStack = START_STACK
  aiStack = START_STACK
  dealer = 0
  handNum = 0
  blindLvl = 0
  sbCur = 10
  bbCur = 20

  MATH SET 0, profH()
  MATH SET 0, memH()
  MATH SET 0, brainH()

  vpipNum = 1.5 : vpipDen = 3.0
  pfrNum = 0.8  : pfrDen = 3.0
  foldNum = 1.5 : foldDen = 3.0

  oppState(0) = 64
  oppState(1) = 45
  oppState(2) = 58
  oppState(3) = 122
  memState(0) = 19
  memState(1) = 64
  memState(2) = 102
  memState(3) = 64
  brainState(0) = 90
  brainState(1) = 109
  brainState(2) = 50
  brainState(3) = 64
  brainState(4) = 64
  brainState(5) = 80
  momentum = 0.0
  logLine$(0) = "WELCOME TO PICOCALC HOLD'EM"
  logLine$(1) = "TOURNAMENT MODE (LVL UP: " + STR$(HANDS_PER_LVL) + " HANDS)"
  logLine$(2) = "START BLINDS: $" + STR$(sbCur) + "/$" + STR$(bbCur)
  logLine$(3) = ""

  DO WHILE pStack > 0 AND aiStack > 0
    PlayHand
  LOOP

  CLS ColrBG
  RBOX 24, 96, 272, 110, 6, ColrBright, ColrPanel
  IF pStack > 0 THEN
    PlaySfx 4
    TEXT 160, 125, ":: MATCH VICTORY ::", "CM", 1, 1, ColrBright, ColrPanel
    TEXT 160, 150, "AI_BOT BUSTED!", "CM", 1, 1, ColrMid, ColrPanel
  ELSE
    PlaySfx 5
    TEXT 160, 125, ":: BANKRUPT ::", "CM", 1, 1, ColrErrFg, ColrPanel
    TEXT 160, 150, "AI_BOT TOOK ALL CHIPS", "CM", 1, 1, ColrMid, ColrPanel
  ENDIF
  TEXT 160, 180, "[SPACE] NEW MATCH   [ESC] EXIT", "CM", 1, 1, ColrBright, ColrPanel
  FRAMEBUFFER COPY F, N

  DO
    endK$ = INKEY$
    IF endK$ <> "" THEN
      endAsc = ASC(endK$)
      IF endAsc = 27 THEN ExitGame
      IF endK$ = " " OR endAsc = 13 THEN EXIT DO
    ENDIF
    PAUSE 15
  LOOP
LOOP

PreflopData:
DATA 99, 92, 86, 80, 76, 66, 62, 58, 56, 52, 48, 45, 42
DATA 88, 96, 82, 75, 70, 60, 54, 50, 46, 42, 38, 35, 32
DATA 80, 76, 92, 72, 68, 58, 50, 44, 40, 36, 32, 29, 26
DATA 74, 68, 65, 88, 66, 58, 50, 42, 36, 32, 28, 25, 22
DATA 68, 62, 58, 56, 84, 58, 52, 45, 38, 30, 26, 23, 20
DATA 58, 50, 46, 46, 48, 78, 50, 44, 38, 30, 24, 20, 17
DATA 52, 42, 38, 36, 40, 38, 72, 46, 40, 34, 26, 20, 16
DATA 48, 38, 32, 30, 32, 32, 34, 66, 42, 36, 28, 22, 16
DATA 44, 34, 28, 24, 26, 24, 28, 30, 60, 38, 32, 24, 18
DATA 40, 30, 24, 20, 18, 18, 22, 24, 26, 55, 34, 26, 20
DATA 36, 26, 20, 16, 14, 12, 14, 16, 20, 22, 50, 28, 22
DATA 32, 22, 16, 14, 12, 10, 10, 12, 14, 16, 18, 46, 24
DATA 28, 18, 14, 12, 10,  8,  8,  8, 10, 12, 14, 16, 42

ProfilerNNData:
DATA 43, 33, 1, 1, -17, 10, 54, 17, -10, -51, 32, 29, -57, -15, 1, 2, 4, -8, -33, -17, 36, -41, 8, -14, 57, -1, 3, -1, 33, 2, 29, -10, -7, 12, -17, 26, -12, -11, -38, 0, -26, 0, -9, 4, 19
DATA -6, -13, 3, -21, 13, -19, -5, 1, 0, 25, 3, 14, 1, -87, -4, -38, -79, 0, -57, -91, -7, -6, -15, 19, 51, 27, 11, 10, 47, -13, -15, -7, 32, -45, -8, 22, -5, 11, 7, 14, 6, 41, 0, 16, 19, 10
DATA -12, -1, -3, 43, 5, -9, 9, -21, 1, 12, 8, -19, -21, 26, 26, 20, -1, -35, -26, 32, 40, -27, -19, -3, 11, 32, -15, 14, -56, -4, -29, 14, 79, -31, 36, -8, 54, 14, 63, -36, -63, 38, -17, 8
DATA 0, 64, -36, -77, 24, 37, 72, 7, -14, -21, -46, 28, 111, -11, 46, -13, 9, 17, -5, -45, -37, -59, -31, -37, 25, 56, 21, -30, -23, -79, 63, 68, 18, -12, -29, 50, 42, 10, -46, 12, -25, 21
DATA -6, -83, -3, -2, -31, 30, -73, 19, -29, 6, -8, -70, -498, -63, 14, 74, 53, 11, 25, -27, -233, -46, 18
DATA 44, 36, 51, 57, -31, 22, -58, 1, -9, -23, 23, -69, -17, 25, -19, 11, 43, -26, -83, 19, 30, -29, -40, 61, 14, 43, -26, 30, -27, -19, 39, -74, -3, 7, 5, 6, 46, 0, -18, 12, -40, -27, -12
DATA -102, -1, 65, -17, 18, -20, -5, 11, -33, 17, 24, 15, -24, -19, 3, -1, 7, 0, -25, -27, 46, -5, -1, 0, 4, -6, -5, -36, -56, 46, -96, -1, -24, -4, -30, -45, 12, -4, -19, 30, 85, 57, -73
DATA -28, -23, 30, -27, -116, -46, 10, 39, -8, 13, -18, 70, 77, -25, 6, 33, 9, 18, -23, 36, 26, -9, 25, 11, 99, 14, -41, -3, -4, -8, 5, -16, -65, 12, -8, 25, 17, 30, 17, 7, -27, -22, -10, -3
DATA 17, 37, -3, -16, 18, -26, 4, 17, -9, 8, -5, -6, 28, -31, -3, 16, -16, -1, 7, -1, 34, -18, 4, -6, 20, 20, 22, -61, -51, 47, 42, 65, 4, 17, 13, -36, 4, -19, -1, 22, 5, -17, 4, -49, -13, 2
DATA 17, -9, -10, 15, -1, -30, -18, 6, -18, -84, 0, -17, -1, 18, -31, -2, -18, -21, 2, -2, 9, 72, -35, 47, 10, 17, 50, -21, 25, 64, 6, 0, -13, 3, 18, 5, -28, 4, -8, -7, -7, 2, -45, -42, -36
DATA -74, 59, -208, -37, 3, -3, 0, 11, -9, 69, 6, 41, 58, -5, -25, -9, -54, 13, 2, -86, -20, -22, 50, -24, -35, 10, 1, -17, -18, -63, 26, 61, -15, 43, 14, -23, -79, -75, 28, -8, 2, -14, -50
DATA -15, 32, 18, 11, -25, 19, 38, 35, 4, -30, 27, 2, -14, -29, 90, -26, 3, -25, 10, -6, 18, 36, 11, -7, 9, -38, 4, 92, -13, 32, -6, -23, 7, -18, 1, -14, -12, 8, -6, -36, 20, 13, -11, -34
DATA -15, 18, -11, 30, -1, 1, -20, 7, 20, -13, 6, 10, 13, 23, -5, 28, -10, 42, 23, -23, -32, -5, 48, -15, -71, -30, 15, 7, -8, -38, -65, 12, -20, -42, 61, -205, -16, -5, -50, -12, 39, 13
DATA -98, -189, -179, 185, -17, 11, -33, 33, 137, -75, 0, -43, -1, 88, 61, -148, -14, 2, 19, 2, -33, -35, -15, -54, -12, -8, -26, -9, -43, -13, -39, 2, 10, -22, -81, -13, -19, 36, 26, 28, 13
DATA 80, 56, 1, -4, -6, -32, -13, -44, 31
DATA -5318, 3076, -1512, 5307, 4964, -3490, 2780, -1149, -2539, 2621, -1631, 718, 957, -1189, -323, -2171, 1497, 1450, 726, -4512
DATA 4, -5, -37, -1, -47, 191, 10, 524, 4, 134, 142, -42, 405, -43, -108, -24, -21, 8, 8, 58, 17, -133, -16, 67, -36, 86, 14, 595, -52, -35, 203, -55, 158, 10, -254, 7, 2, 45, 21, -26, 25
DATA -33, 18, -22, -1, 55, -22, 96, -55, 63, -36, 16, -60, -45, -15, 38, -15, -24, 43, -11, 57, -157, -58, 23, -195, 6, -30, 573, -48, -9, 12, -45, 70, 13, -179, 7, -143, -8, -19, -30, -39
DATA -69, -39, 1, 16, 219, -9, -32, 47, -1, 5, 36, -70, 21, 0, -47, 15, -25, -9, 50, -139, -189, -48, -74, 26, 29, 6, -203, 23, -117, -121, 14, -62, -41, -140, 36, -16, -74, -85, -26, 5, -53
DATA 16, 42, -26, 60, -22, -43, 1, -90, 13, 130, -111, 41, 52, -5, 24, 74, 25, -114, 44, 87, -50, -40, 8, -43, 19, 124, 17, 58, -22, -87, 74, -1, -177, 6, -73, -7, 22, -79, 35, -244, 35, 58
DATA -164, 79, 38, 600, -2, 20, -41, 94, 50, 113, -20, -30, 60, 100, -15, 127, 66, -101, 71, -752, 75, 461, 77, -469, -20, -171, 63, 10, 648, -44, -129, 45, 25, -34, -1, -186
DATA -5038, -3724, -1270, -434, 3830, 12263, -2321, 1945, -1474, -4584, -1130, 2621, -9883, 882, -2812, -204, -931, 567, -4547, -647
DATA -5, -18, 19, 20, -6, 49, 4, 6, -9, -7, 0, -15, 30, -4, 22, -7, 8, -16, -3, 18, -3, 26, 9, 4, 38, 17, 13, 26, 23, 12, 39, 81, -13, -19, -22, 2, 12, -34, 8, 16, -12, 35, -8, -5, -27, 5
DATA -18, 4, 54, -35, 10, 0, 18, 20, 21, -9, -17, 14, -10, -25, -18, -28, -9, -29, -13, 7, 12, -29, -40, -30, -27, -1, 26, -6, 20, 2, -17, 10, 64, -22
DATA 4501, 3918, 3022, 1454

MemoryNNData:
DATA -28, -11, 3, -34, 52, -54, -41, 1, 48, 37, -85, -10, -51, 33, 27, -21, 51, 31, 50, 15, 12, 34, 43, -48, 82, -29, 1, -5, -4, 4, 9, -32, 27, -2, 12, -14, -78, -6, 15, 36, -10, 11, 94, -72
DATA 64, -43, -2, 0, 15, -1, 51, 66, -18, -9, -40, 40, -44, 17, -1, 23, -33, 21, 1, -108, -53, 25, -32, -8, -47, -37, -24, -8, -47, 16, 78, 17, 62, 31, -11, -7, 7, -5, 2, 11, -19, -3, 1, -1
DATA -4, -21, -52, 18, -32, 11, 0, 3, 13, 3, -5, -16, 39, -46, 37, -74, -9, -28, -11, 1, -21, 15, 42, 43, -49, 5, 7, 3, -22, -23, 8, 11, 47, -19, 123, 3, 27, -52, 85, 48, 11, 37, 16, 79, 1
DATA -20, -36, 17, -51, 48, -7, 26, 15, -11, 0, 5, 1, -8, 15, 15, -64, -77, 13, 14, -49, -3, -25, 35, 58, -7, -37, -33, -20, 99, 36, -17, -13, 31, -62, -69, -21, 9, 8, 10, 49, -2, 33, 26, 4
DATA -44, -6, 6, -31, -26, -4, 51, 20, -19, -1, 42, 99, -63, 69, 28, -4, -11, 60, 57, 5, -5, -36, 44, -12, 16, -14, -45, -6, 42, 8, -17, -33, 86, -399, -45, 276, 38, -112, -25, 8, -3, 110
DATA -59, -19, -2, -11, -38, 2, 12, -2, -3, 4, 17, -40, -16, 9, -6, 10, -2, -15, -1, 9, 17
DATA 24, -13, -2, 25, -24, -2, 59, 5, 13, -21, -81, -184, 91, -5, -22, 16, -21, -13, 0, -17, 11, 8, 24, -52, 16, 8, 27, 9, -8, -38, 10, -6, -27, 17, 31, 3, 5, -18, -7, -7, -25, -16, -13, -12
DATA -15, 20, 9, 35, -3, 39, 12, 35, -10, 16, 6, -9, -25, 42, -27, -3, 0, 32, -5, -27, -26, -7, 9, 4, 18, -47, -24, -21, 20, 8, 16, 9, -20, 44, 17, 8, -99, 20, 6, -12, 7, 0, -28, 14, -26
DATA -14, 58, 39, 25, -12, 1, -6, 31, -19, 11, -5, 21, 11, -6, -97, 9, -6, -21, -22, -21, 26, 3, 50, -2, 2, 4, 4, 29, -8, 8, 45, 33, -23, -3, -37, 4, -9, 19, -18, -10, 34, 0, 5, -10, 15, 5
DATA 9, 37, -37, 7, 17, -38, 32, 7, -62, 13, 0, 17, 4, 21, 14, -10, 5, 10, -3, -3, -1, 5, 25, 2, -13, -63, 5, -3, 51, 9, -6, 3, 14, 63, -72, -14, 32, 4, -15, -23, 5, 5, -23, -26, 60, -5, -15
DATA 0, 34, 3, -14, -6, -4, -10, 51, -9, 22, 30, 28, -57, 6, 3, -4, -61, -28, 13, -9, 13, -147, -2, 4, -2, 29, -4, 9, 40, 55, 0, -10, 11, -17, -9, 1, 0, 4, -15, 14, -1, -56, -1, 16, 5, -8, 7
DATA 12, 44, 79, 3, -33, 6, -4, -7, -1, -3, -14, -31, 20, -34, -35, -31, 16, 64, 25, -57, 15, -53, -100, -3, 26, 7, 34, 24, -19, -1, 27, -7, 37, 18, -39, -8, -1, 12, -19, 12, 59, -24, -41
DATA 35, 19, -16, -11, -30, -7, -4, -18, 21, 7, -14, -104, -4, -13, 14, 36, 4, -39, -7, 33, -2, -22, -44, -5, 12, -35, -12, -2, -43, 13, -8, 1, 2, -13, 5, 11, -3, -13, -16, -52, 12, -36, -1
DATA -4, -3, -7, -50, 30, 29, 8, -4, -42, -2, 0, -56, 5, -2, 4, 14, -6, 17, -6, 1, 5, 19, -13, -2, -3, -63, 15, -11, -72, 2, -17, 7, -9, -2, -8, -11, -16, 40, -21, -25, 15, 21, 0, -10, -4
DATA -42, -5, -8, -176, -8, -33, -13, 6, -35, 139, 30, 23, 29, 45, -78, -60, 23, 18, -20, -60, -90, -21, 11, 32, -17, 15, -1, -20, 75, -41, 17, -54, -33, 26, -5, 20, -15, 35, 32, -8
DATA 1218, 5445, 1642, -16003, -8396, 4921, 1440, 1711, -246, -2032, -1020, -2601, 2915, 4402, 3530, 4010, 10390, -2961, -2155, 89
DATA -46, -18, 37, 4, 9, -83, -32, 122, 56, -216, -107, -148, -12, -56, 39, 8, -131, 200, 98, 93, 8, 17, 30, -34, -35, 0, -10, 238, 0, -40, 106, 27, 70, 6, -5, -27, 209, 536, -5, -1, 9, -32
DATA 90, -19, -45, -19, 16, 369, 13, 110, 121, -28, -14, -19, 14, 57, -24, 595, 11, -2, -84, -48, -61, -5, -94, -8, -46, -101, -79, -235, -105, -43, 8, -3, -41, -6, -112, -267, -10, -71, -26
DATA 9, 11, -9, 11, 25, 5, 25, -1, -116, -39, -121, -13, 24, -11, -14, -2, -61, 1, 12, -80, 8, -19, 42, -49, -6, 11, 72, -85, -97, -11, -27, -6, 8, -31, 11, -138, 133, -32, -55, 27, -1, -67
DATA 14, 15, -139, 46, 56, 41, 6, 308, 39, -15, 91, -63, -91, 104, 370, 222, 42, 11, -20, 26, -41, 57, -33, -13, 180, -236, -227, -49, 70, 56, 15, -22, -43, 76, -110, -246, -26, 18, 98, 262
DATA 25, 511, 201, 56, 158, 39, 99, 106, 77, -32, 33, 22, 88, 588, 386, -220, 87, 33, 8, -24, 18, -8, 48, -12, -65, 235, 318, 70, 109, 24, 208, -3, -186, 13, 480, 300, 71, -1, 115, 6, -10
DATA 34, -12, 144, -192, 42, 173, 51, -103, -136, -13, 65, 49, 35, 407, 134, 120, 47, -14, -27, 6, -8, -32, 13, 6, 1, -148, -77, -68, 17, -6, -2, 15, -41, -11, -4, -16
DATA 13135, 7755, 1711, -272, 12587, 6574, 7076, 18620, -6236, -15957, -6918, 729, -1572, 3770, 2134, 2251, 13035, 18304, -40638, -4207
DATA -79, -71, 21, 4, -21, 15, 22, 11, 73, 24, -1, -1, -2, 25, -54, -28, 16, 61, -1, -1, -18, 69, 10, 4, 57, -73, 13, 1, 37, 38, 9, 6, -15, -2, -5, 71, -10, -4, -3, -46, -8, -14, -29, 0, 11
DATA 2, -65, 0, -10, -31, 34, 7, 0, 16, 37, 5, -29, -26, 24, 16, 55, -15, 37, 15, -28, 46, 6, 1, 51, 44, -14, 0, 22, -19, 8, -112, 4, -4, 13, 5
DATA 696, 472, 5611, 4512

BrainNNData:
DATA 20, 1, -29, 1, -2, -19, -2, -17, 65, -12, 6, 38, -6, -8, 35, -58, -38, 7, 15, 110, -38, 12, 19, -45, 34, 25, 55, 36, -56, -13, 38, 8, -10, 34, 72, 14, 18, -3, 3, 30, -58, 26, -30, -20
DATA 10, 21, 52, 38, -48, -30, -14, -11, -15, 7, 10, -10, 6, -10, 23, 20, 0, -6, 31, -9, 8, 15, -32, 16, 10, -12, 16, -6, -45, 19, -16, -5, -73, 51, 5, -31, -7, 60, 25, 39, 31, 41, 18, 22
DATA -31, 19, -48, 65, 28, -64, 9, 17, -55, -9, -63, -72, -1, -16, 23, 14, -77, -6, -11, 17, 11, 11, 9, 33, 14, -7, -47, -9, 2, -2, -9, 1, 35, -23, -2, 26, -8, -33, -24, 25, 16, 8, 28, -22
DATA -61, -16, 12, -1, -5, -18, 6, -28, 28, -28, -59, -22, 1, 8, -3, -13, 20, 18, -8, -33, -39, 11, -84, -59, -25, -14, 1, 7, -66, -57, -6, 42, 16, -25, -14, 26, -20, -31, -12, -6, -2, 24
DATA 21, 7, 29, 9, -14, 27, 35, 11, 24, 18, -2, -49, 2, -14, 11, -15, -6, -22, 22, 12, 20, 34, 7, -5, -96, -19, 8, -3, -31, 11, 39, 25, -18, 3, 20, 2, -26, 5, -23, 4, -31, -4, -5, -28, -3
DATA -20, 16, 15, 6, 45, -3, -6, -2, 82, 175, -19, -4, 4, -3, -31, 8, 32, -11, 95, 61, -55, 8, -10, -33, -1, 10, -12, 8, -10, 11, -37, -5, 53, -2, 3, 30, 0, 1, -2, -2, -1, 14, -25, -1, 7, 16
DATA -1, -8, -12, 4, 7, 0, 2, -47, 4, 0, -39, -2, -2, 0, 35, -16, -40, -67, 0, 0, 0, 1, -20, 55, 7, 2, -1, -27, 0, -5, -4, 6, 1, -1, -1, -58, 9, 0, -1, 0, 0, 1, -4, -1, -1, 45, 6, 0, -6, -1
DATA 6, -13, 20, 10, 2, 20, -6, 36, 21, -24, -4, -4, 0, 509, -1, 1, 45, -6, 0, -5, 3, 11, 212, 94, 40, 2, -16, -4, -38, 28, -12, -44, -43, -29, 11, 16, -57, -20, -13, 13, 17, 280, 7, -31, 52
DATA -8, -26, 16, 31, 73, -25, 27, -23, -21, 53, 8, 9, -8, -2, 19, 36, -17, -1, 1, 68, -8, -9, -28, -17, -73, -42, 54, 16, -9, -7, 3, 5, 62, 196, 122, 0, 1, 20, 44, -10, -43, -5, -41, -16
DATA -7, 9, -10, -124, 23, 1, -10, -11, 238, -63, -23, -8, 0, -79, -14, -26, 41, 232, 79, -51, 7, 43, -26, -26, -31, -16, -52, -28, -18, -13, -13, -61, -35, -7, 46, -35, 260, -26, 56, -44
DATA 50, -37, -15, 3, -68, 38, 26, -3, 3, 44, 7, -13, -34, 0, -3, -15, -40, -42, 19, 54, -22, 29, 33, 31, -24, -48, 19, 5, 18, 29, -18, -3, -27, -20, 22, 24, 20, 4, -9, 3, 27, -44, -26, 22
DATA -7, 43, 33, 20, -44, -1, -9, -15, -2, -63, 36, -24, 1, -15, 17, 18
DATA -7, 32, -17, 10, -25, 60, 32, 31, 4, -13, -57, 26, -8, 17, -4, 18, 6, -22, 1, 2, -97, -25, -26, -3, 0, 46, -16, -5, -26, -26, 49, 8, 4, 3, 5, -7, 68, 52, 8, -16, -7, 1, -85, -45, 21
DATA -43, 2, -4, 19, -68, -4, -14, 7, 2, 20, 28, -1, -209, 7, -8, 5, 4, 29, -35, -8, 16, -21, -52, -18, 12, 8, 17, -21, 18, 26, -7, -17, -8, 17, -12, 14, -17, 32, 54, -25, -44, 17, -12, -4
DATA 4, 26, -15, 9, 0, -25, 27, -25, 3, -45, 25, -3, -14, 0, 1, -57, 3, 6, -19, 4, 3, -17, 16, -122, -16, -173, 3, -11, 5, -4, 1, -23, 33, 26, 240, -91, 0, 34, 52, 33, 55, 5, -4, -325, -18
DATA -2, 8, -3, 4, 10, 113, -5, 13, -16, -4, -15, -11, 4, -4, -19, -30, 19, 14, -21, 2, -23, -84, -17, -37, -2, 14, 46, -66, 1, -10, -30, -20, -15, 33, -60, 16, 21, -18, 14, 12, -28, -20, 15
DATA 25, 14, -11, -7, 25, -28, 36, -30, 8, 11, 9, 26, 13, 4, 25, -11, -19, 23, -4, 8, -243, -26, 0, 4, 22, 2, -7, -26, -49, -130, -7, 131, -1, 33, 19, 32, -32, -10, 10, -218, -30, 8, -120
DATA 11, -20, 2, 2, -28, 3, -33, 30, -4, 0, 20, -13, 14, 28, 23, 2, -17, 9, 3, -22, 21, 8, 19, -7, -26, -12, -8, 0, -3, 15, -8, -7, 0, -8, -6, 29, 14, 22, 25, 9, -22, -29, 32, 24, 25, 4, -32
DATA -10, -38, 5, -8, 32, 1, 15, 7, -3, 17, 27, -27, 7, -16, -15, -18, 4, 9, 7, 10, -14, 6, -10, 21, 6, -22, 4, -16, -33, 3, -10, -11, 21, 7, -21, -10, -17, 3, 19, 22, 17, -46, 23, 26, 26
DATA -31, 20, 30, -31, -3, 12, 13, -7, 7, -16, -49, 5, -18, -15, 3, 15, -9, 20, -7, 9, -12, 7, 18, 11, 11, -31, -9, -1, 4, -16, -15, 8, 7, -1, -12, 18, 17, 2, -12, -33, 1, 8, 23, 10, -9, -29
DATA -13, 19, -6, 13, 14, -24, 29, 8, 18, 5, 17, -1, -4, 7, 33, -3, -8, 13, -20, 4, 23, -27, -41, 8, -3, -14, -39, -32, -7, 17, 0, 1, 15, 32, -4, 10, 12, 32, -5, 0, -1, 9, -11, -14, -18, 44
DATA 3, -13, 31, -24, -17, -4, 20, 19, -43, 31, 11, -1, -1, -7, 2, -1, -106, -45, 39, -11, 4, 3, 32, -38, -16, 92, 61, 41, -30, 15, 35, 16, 51, 105, -5, -26, 51, 66, 9, -4, 0, 7, 30, -3, -1
DATA -19, 1, -15, -4, -23, -5, -14, -8, 30, -14, 13, -20, -30, -4, -7, -5, 30, 8, -24, -21, 32, 21, -23, -6, 23, -33, 28, 3, -15, -9, -6, -39, 49, -8, 28, 20, -39, -13, -12, -1, -6, -20, -6
DATA -7, -14, -8, 1, -1, 25, 22, -39, 4, -23, 10, 59, -14, -29, -9, 5, 8, 2, 15, -12, 18, 21, -19, 32, 23, 5, -28, -34, -24, 28, -12, 8, 26, 10, -3, -16, 6, 36, -24, 2, -20, -10, -29, 17
DATA -10, -3, 38, 31, 21, -43, 8, 10, -17, -5, -26, -20, -23, -1, 18, -7, -2, -8, 30, 26, 12, -2, 15, 34, 47, -9, 83, -41, -35, -1, -42, 16, 16, -78, 20, -53, 14, -1, -32, 1, -72, -74, 17
DATA 58, 92, -8, 23, -67, 19, -4, -4, -122, -3, -21, 12, 5, 15, -2, -28, 25, 8, 2, 18, -2, 10, -15, 8, -18, -11, 6, -20, -17, -6, -18, 8, -11, -29, 16, 4, 23, 24, -5, -40, 2, 12, 7, 4, 5, 16
DATA -50, -22, 22, 13, 0, -39, 65, -10, -5, 2, -11, -84, -25, -10, -9, 31, 21, 15, 4, -15, -13, -3, 12, -6, 9, -15, -25, 11, -32, -8, 23, 27, 22, 36, 12, -23, -14, 1, -5, -50, -13, 12, -18
DATA -8, -5, -27, 11, -24, 4, -25, -23, 0, 7, -6, -12, -7, 7, 26, 52, -21, -6, -14, -22, 8, -52, -12, 7, -13, 3, 11, 18, -1, -3, 29, -7, -16, 22, -5, 34, 1, -1, -20, -6, 3, 11, -12, 21, -12
DATA -3, -33, 45, -25, -12, 3, -33, 32, 31, -5, 7, 14, -11, 2, 19, 5, 37, 3, 7, 2, -2, -5, -50, -17, -26, 4, -8, -13, -1, -3, 37, -4, -16, -12, 10, -29, 11, 3, 6, 22, -25, -23, 43, -19, -3
DATA 0, -2, -7, -8, -36, -1, 27, -30, 11, 11, 1, 0, -12, 19, -14, 5, 33, -1, 15, -35, 7, -31, 19, -14, 5, 5
DATA 326, -1181, -1870, -1063, -2802, 92, 706, 5956, 5163, -1617, -465, 4362, -2494, 1939, -1439, -1986, -2035, -2118, 1198, -261, -6347, -637, 936, -2405, 2451, 2462, 1301, 3407
DATA 3, 77, 8, -1, 189, 0, 6, 4, -8, -85, 6, -5, 3, 17, -24, -178, -34, -6, -12, -2, 108, -3, 0, -35, -27, 9, -15, -2, -44, 414, -9, -3, 111, 1, -18, 6, -14, -88, -52, -3, -42, 0, -10, -166
DATA -46, -16, 6, -1, -200, 36, 0, 1, 9, 7, 4, -11, 13, 213, -42, -10, 52, 4, -5, 0, 15, -74, -20, -7, 1, 3, 23, -181, -57, -24, 22, -5, -337, 28, -2, 13, 19, 11, -31, 3, 50, -22, -116, 25
DATA -5, 3, -27, 90, 50, -21, 1, 9, 20, -2, -25, -179, -10, -36, 24, -19, -60, -32, -3, -65, -13, -70, -30, 25, 14, -37, -1, 2, -69, 1, 0, -5, -11, -76, 10, 2, -31, 24, -18, -182, -13, -26
DATA 7, -12, 90, -21, -1, -48, 0, 8, -3, 3, -13, 36, 48, 1, 131, 0, -2, -2, 4, -118, 32, 2, -31, 7, -29, -174, -4, -31, -3, 10, 11, -7, 0, -21, 10, -3, 0, 1, 14, 23, -19, 2, 108, -1, 2, -1
DATA 6, -27, 3, -4, 33, 8, -42, -214, 5, -47, -6, -5, -57, -12, 0, -51, -6, -3, 7, 0, -36, 55, 10, -2, 101, 2, -2, 7, -24, -39, -2, 4, -18, -14, -37, -164, -21, -47, 9, -22, 30, -31, -1, -32
DATA 15, 21, 1, -9, 13, 14, 36, 1, -146, 1, 0, 0, -6, -73, 25, -3, -15, -54, 0, -214, -51, -20, -3, -1, 194, -40, -1, -35, -8, 2, 16, 5, 2, -58, -30, 1, 98, 0, 2, -1, 2, -40, 17, 0, -21, 0
DATA -24, -135, 32, -2, -1, -2, -7, 1, 0, -23, 1, 5, -1, -3, -20, 315, 29, 1, 147, 1, -1, -5, 44, -34, 24, 1, -28, -5, 12, -163, 1, -4, 5, 11, 104, -21, 0, -50, 7, -2, 9, 10, 5, -147, -182
DATA 14, -108, -2, 0, 2, -11, -17, -1, -1, -37, -27, -10, -63, 23, 18, -8, -6, -237, -8, 1, -31, -17, -25, 31, 7, -2, 323, -184, 38, -216, 1, 27, -26, -11, 29, 218, -15, -24, -22, 3, 23, -10
DATA 6, -23, 503, -130, -18, -6, 17, 11, 6, 23, -49, -2, 84, 10, 23, 13, 9, -37, -17, 1, -16, -21, -5, -2, -4, -48, -6, 11, -17, 14, -4, 89, 31, -9, -48, -7, 12, -6, 4, -4, 363, -222, 22
DATA -165, -13, 27, -42, 0, 4, 216, -12, -10, 4, 4, -20, 18, -54, -73, 555, -86, 22, 20, 31, -15, 16, 84, -42, -6, 321, -178, 1, -186, 16, 68, -8, -36, 40, 240, 27, 24, -18, 5, -9, -19, -13
DATA 0, 536, -128, 5, -1, -5, 8, 8, 51, -16, -17, 121, 11, -18, 30, -12, 13, 10, -25, 18, -2, 19, 20, 3, -10, -59, -5, -20, -37, 24, 89, -34, 22, -4, 22, 8, -26, -1, 22, 43, -19, -8, 88, 0
DATA 29, 9, 22, 31, 27, -16, 31, 3, -8, -80, 40, -12, 17, -20, 70, -4, -9, -59, -14, -22, 33, -3
DATA -4845, 2491, 393, 6786, 12070, 6626, -545, -6250, 1526, -7832, 669, -5730, -1215, 12782, -1045, -22124, -1480, -2756, 3770, 262, -3852, -976, 7529, -1060, 3771, 2004, 1716, -1135
DATA -53, 12, 4, 12, 3, -18, -78, -2, -28, -14, 7, -2, -14, 6, -10, -4, -1, 16, -11, 0, 10, 17, -74, 51, 0, 0, 0, -1, 77, 0, -12, -52, 6, -18, 30, -14, 11, 8, 70, 2, 3, 17, -40, 42, -25, 27
DATA 24, 35, -2, 32, 37, -4, 34, -12, 2, 12, -9, -52, 8, 37, 3, 2, -8, 3, 6, -37, 50, 14, -38, 0, 10, -5, -31, -39, -16, -2, -5, -29, 6, 3, 5, -18, -99, -22, -12, -14, -21, -38, -21, 10, -3
DATA -1, 2, -2, 2, 6, -9, -30, 13, -54, 5, -19, 10, -21, 11, -55, 27, 59, -3, 28, 35, 13, 53, -20, -6, -7, 16, 32, -3, -26, -31, 2, 0, 10, -6, 70, 10, 5, 2, 25, 28, 23, 10, -69, -2, 18, -19
DATA 10, -10, 15, 12, -2, 9, 31, 1, 29, -43, 49, -22, -54, 6, 4, -17, -2, 37, 43, -2, 8, -2, 25, 13, 70, 56, 19, 13, -33, 42, 33
DATA 2128, 3785, 1014, 1509, 2337, 1195

PreflopNNData:
DATA 0, 0, 0, 12, 47, 63, 85, 128, 128, 0, 0, 17, 58, 82, 100, 118, 128, 128, 0, 0, 54, 113, 128, 128, 128, 128, 128, 0, 0, 0, 28, 61, 96, 128, 128, 128
DATA -251, -68, -7, -51, 100, 49, 30, 79, -63, -17, -100, 40, -59, -240, 156, 122, -172, 79, -43, 81, -19, 109, -15, 114, -92, 68, 87, -60, -65, -26, 115, -12, -99, -43, 129, -106, 4, 108
DATA -57, -112, 1, -44, -202, 108, 9, 102, 106, -26, -1, -10, 9, 24, 3, 8, 7, 7, -29, -17, -3, 20, 1, -12, -1, 2, -2, 14, 0, -3, 11, 0, 42, 33, 2, -11, -20, 11, -16, -10, 31, -16, -1, -6
DATA -17, 5, -2, -8, -50, -21, -42, -11, 8, 11, -3, 14, 7, 41, 2, -11, -30, 5, -56, 5, 5, -6, 55, 13, 7, -6, 66, -1, 50, 47, -36, 19, 58, -11, 13, -77, 42, 36, 42, 11, -22, 37, 18, -107, 1
DATA -11, -112, -33, -14, 3, 9, -39, 58, -61, -6, 37, -6, 49, 81, 13, 54, 8, 4, 74, -39, -38, -28, 9, -22, 44, 4, -37, 19, 1, 29, 23, 7, -25, 17, -26, -8, 47, 26, -3, -64, -117, -44, -58, 60
DATA -27, 43, 23, 7, -37, -13, 5, 39, 11, 11, -12, 83, -358, 49, 21, 24, -98, -7, -61, -2, -18, 58, -57, -6, -120, -36, 79, 22, -4, -117, -44, 70, 28, 56, 29, -17, -92, 84, -59, -57, -115
DATA 32, 2, -26, -204, -1, -18, 0, 92, 44, -86, 16, 6, 152, -25, 24, -3, -76, -10, 14, -35, -47, 44, 8, -11, 93, -119, 162, -30, 0, 0, 0, 0, 1, 0, -1, 1, 0, 0, 0, 4, 2, 0, 0, 0, 0, 3, 0, 1
DATA 1, 1, 29, 0, 1, 3, 0, 0, -1, -1, 0, 17, 0, 0, 0, 0, 1, 0, -1, 1, -3, 0, 0, 1, 1, 0, 1, -42, 0, 1, -11, 6, 9, 7, 118, -33, -4, -60, 6, -19, -22, -3, 10, -10, 12, 34, 1, 8, -8, 2, -22
DATA -21, 0, 6, 13, -7, -15, 1, -36, 21, 3, 20, -7, 4, -2, -29, -70, -9, -29, -4, 3, 1, 10, -7, -7, -9, 0, 2, 0, 3, 3, -9, -8, 11, 6, -12, 0, 32, 3, -1, -2, -1, 1, -9, -3, -3, 1, -2, 4, -2
DATA 2, 15, 1, 0, -3, 0, -1, -29, 0, 5, -3, 3, 18, 6, 4, 1, 4, 11, 3, -1, -3, 0, -2, 6, 1, 5, -3, 3, 6, -3, -6, -1, 0, 8, 0, -10, 0, -2, -2, -3, 4, -4, -1, -2, 0, -2, -16, -5, 0, -39, -8, -2
DATA -5, -1, 22, -21, 1, 7, -3, 4, 16, 0, -10, -2, 0, -10, 1, -3, -6, 1, -1, 1, 0, 3, 2, 3, 2, -10, -13, 2, -1, 6, 0, -33, -8, -3, -5, -1, 0, -2, -1, -2, 9, -1, -45, -49, 0, 25, -3, -1, -6
DATA -3, 4, -43, 0, 4, 2, 4, 11, 5, -3, -2, -8, 31, 5, 0, -7, 16, 0, -9
DATA 148, 10181, 9658, 5601, 8497, -1019, 351, 2922, 5884, 4354, -2853, 2832, -2196, 2329, -2152, 5144, 5096, 6461, 4926, 4429, 2962, 4192, 1925, -1315, 6653, 5857, 2348, 3993, 302, 8298
DATA 2189, 1930, 6669, 9622, 904, 5891, 3683, 4404, 2557, 11908, 4626, 1954, 3402, 3313, -3814, -978, -2333, 2664
DATA 332, 160, 46, -3, 2, 9, 7, -22, -109, 28, -15, 26, 4, 267, -22, 71, 141, -32, 67, 3, 26, 84, 31, 196, 33, -63, -22, 109, -73, 403, -20, -92, 356, 95, 22, 130, -10, 32, -60, 322, 258, 6
DATA 44, -21, 24, 133, 2, 37, 394, 167, -14, 136, 28, 35, 18, 35, 20, -13, 155, -59, 23, 342, 35, -37, 413, 1, 8, 125, -122, -5, -110, 21, -14, -4, -5, -52, 44, 463, -45, -92, 515, 95, -28
DATA 116, 4, -36, -29, 272, 56, 16, 102, 14, -9, -24, -14, -117, 342, 153, 16, 42, 2, -35, -6, 11, -2, 32, -51, -68, -2, 325, 38, 91, 223, -10, 11, 82, -21, 37, -15, 207, 10, -11, -4, 20, 3
DATA 367, -1, -132, 278, 72, 33, 29, 2, 13, 17, 120, -36, -2, 113, -9, -5, -60, 6, -40, 403, 37, 10, 79, 30, 1, -2, -4, 24, -1, 31, -19, 35, 225, 64, 154, 153, -10, 19, 81, 37, 35, -36, 148
DATA 90, -5, 26, 54, 68, 114, 30, -119, 299, -55, 17, 55, 9, -23, 58, 106, -24, -2, 85, 39, 30, 118, 14, -51, 410, 146, 7, 86, 3, -6, -7, 3, 11, 6, 54, -35, 6, 316, 34, 62, 209, -1, 5, 57
DATA -58, 16, -43, 72, 36, -16, -4, 39, 16, 214, 2, -108, 259, 30, 1, 102, 1, 9, -4, 231, 23, -6, 143, 6, 4, 60, 1, -46, 249, 176, 20, 180, 8, 10, 149, -8, 7, 60, -11, -162, 16, 194, -9, 56
DATA 274, 4, -45, 75, 8, -12, -127, -48, 30, -20, 9, 43, 25, 374, -70, -135, 401, 122, -46, 56, -19, -52, -90, 261, 308, 24, 99, 29, -7, 93, -1, -2, 424, 173, 7, 116, 7, -2, -12, 0, 15, 7
DATA 14, -52, -4, 274, 27, 82, 201, -8, 15, 75, -44, 33, -36, 110, 37, -17, -5, 46, 18, 200, 0, -109, 285, 88, 4, 83, -4, 7, -4, 229, 7, 0, 117, 8, 3, 81, -1, -30, 435, 78, -6, 119, 6, 23
DATA -2, -8, 15, -10, 115, -57, 1, 254, 53, 89, 169, 32, 76, 80, -24, 64, -27, 197, 16, -9, 5, 2, 19, 138, 19, -34, 289, 19, 17, 13, -9, 22, 5, 167, 15, 2, 93, 14, 30, 30, 3, -99, 345, 149
DATA 32, 82, -33, 65, -9, 21, 27, -21, 150, -168, 16, 213, -18, 144, 145, 9, 83, -29, -34, 1, -129, -171, 53, 0, -16, 71, 61, -194, -25, -122, 140, 65, -29, 69, 17, 10, -74, 385, 91, 32, 162
DATA -4, 24, 279, -21, -87, 373, 103, -17, 30, 7, 6, -10, 9, 20, 1, 81, -83, 2, 277, 80, 78, 168, 18, 41, 86, 23, 49, -22, 137, 24, -5, 15, 38, 34, 286, 14, -63, 258, 10, 26, 15, -10, 28, 6
DATA 230, -10, 23, 101, 23, 29, 148, 4, -25, 407, 89, -17, 64, 4, 23, 9, 8, 13, -3, 63, 3, 27, 207, 101, 97, 140, 13, 19, 98, -40, 77, -46, 50, 5, -12, 11, -16, 25, 162, 26, -28, 248, 18, 12
DATA 83, 6, 31, 18, 99, -13, -5, 82, 37, 27, 203, 8, -41
DATA 54313, 25567, 18878, 15939, 17491, 8800, 6630, 12785, 13633, 10729, 11655, 8865, 11458, 41447, 17065, 22918, 29695, 15709, 17692, 18892, 9895, 18542, 5587, 27314, 18105, 13076, 14709
DATA 15928, 12811, 29232, 14149, -1454, 44302, 15849, 16893, 15660, 11232, 14445, 13886, 43721, 9709, 10123, 22952, 16825, 15158, 16259, 15303, 4626
DATA -114, -52, -21, 27, -89, 23, -301, 246, -4, -185, -50, -180, -194, 7, 143, -124, 262, 11, -41, -69, 68, -54, -60, 104, -43, -39, -28, 31, -174, 81, -21, 2, 185, 7, 22, 64, -24, 3, -13
DATA -38, 42, -5, -54, -33, 37, 13, 2, 54, -150, -77, -36, -87, -145, 25, 30, 52, 109, 0, 7, 83, -68, -57, -29, 43, 32, -44, -81, -29, 28, -92, -30, 91, 85, 18, -17, 57, -37, -41, 59, -64
DATA 31, 132, 18, -49, 11, 13, -63, -50, -19, 141, -40, -24, -35, -21, 10, -85, -96, -53, -34, -30, -5, 15, 56, -83, -5, 91, -46, -8, 29, 48, -57, 36, 54, -89, -40, 4, 80, -48, -85, 16, -11
DATA -47, 27, 1, 93, -32, -44, 55, -43, -7, -48, -7, 49, 67, 20, -23, -27, 3, -14, -2, 11, 50, -16, 58, 22, -38, -4, 41, 38, -23, 11, -6, -30, 23, -37, -31, 44, 65, -15, -1, -18, 8, -7, 16
DATA 49, 0, 15, -63, -11, -18, 1, 8, 56, -30, 24, -19, -41, 70, -15, 2, 40, 118, -51, -55, -12, -76, -49, -5, 15, 4, 9, -15, 37, 20, -17, 62, 20, 25, 7, -46, 1, 65, 13, -38, -4, 14, 12, 49
DATA -3, 19, 15, -18, 0, -6, 9, -91, 30, -12, 13, 25, 24, 14, -17, 79, -2, -52, -12, 12, 57, -35, 15, 1, 8, -48, -21, 0, 30, -4, 1, -3, 14, -31, 40, 70, 61, -63, -93, 169, -72, -37, -62
DATA -214, 28, 6, 101, -102, 11, 12, -20, -3, 33, -30, -76, 47, 12, 32, 0, -29, 0, -33, 8, 10, 7, 13, -6, -15, -21, -8, 19, 8, -55, 3, 10, 40, -5, -30, 37, -27, 44, 23, 40, -2, 44, -12, -48
DATA 50, -13, -46, -7, -109, -52, 24, 59, -12, -16, 37, 0, -12, -41, 49, -4, -6, 72, 6, -251, 408, -81, 69, -166, 170, 73, -150, -56, 14, -60, -19, 102, -30, 46, 130, -43, -29, 36, 56, -8
DATA -181, 46, 48, 30, 25, 24, 2, 60, -31, 12, 56, -34, -31, 95, 96, -43, 22, -72, -62, 64, 43, 2, -12, -24, 2, 41, 16, 14, 14, -103, 42, 104, -100, 136, 45, 27, 48, -99, 27, -83, 24, 31
DATA -12, 31, -2, -39, -44, 0, -65, -101, -102, -39, 77, 20, 9, -125, 126, -12, -89, -99, -34, 60, -37, 87, -54, -5, 61, -44, 36, 53, -14, -59, 10, 9, 7, 11, 37, -53, 21, 73, -87, 13, 49, 16
DATA 53, -38, -21, -48, 37, 13, -63, 68, 6, -10, -37, 43, 14, 92, 118, 63, -26, -153, 80, 28, -47, 97, 21, 35, 66, -75, -27, 19, 25, 45, -22, 17, -41, -40, -55, 65, -20, 4, -28, 9, 38, -31
DATA -91, 239, -176, 67, 157, -34, -55, 55, 47, -157, 111, 37, -31, -68, -6, 1, -31, -46, -39, 21, 24, 30, 5, 26, -18, 14, -12, 14, 37, 10, 19, -12, -25, -33, 18, 18, 20, -31, -15, -29, -17
DATA 9, -16, -211, -130, -91, 39, 102, -84, 9, 16, -73, 8, -34, -89, 62, -101, 46, -106, -38, -387, -212, 77, 76, 33, -118, 34, -23, 18, -16, 17, -10, 16, 19, 4, 27, -5, 4, 33, 9, -19, 6, 35
DATA 13, 44, 1, -21, 4, 0, 1, 37, -3, -17, 7, -50, 15, -1, -23, 41, -31, 106, -61, -20, 25, -462, 16, -11, -2, 37, -47, 16, -79, 16, 7, 76, 18, 70, 17, -27, -98, 111, -27, 59, 70, -81, 31
DATA 46, -47, -57, 56, -29, -15, -1, -9, -33, -20, -27, 43, 63, -46, -42, 33, -54, 23, 9, 51, -60, -19, 78, 14, 15, -7, 11, -46, 56, 16, -2, -17, 5, 36, -44, -33, -61, -24, -32, -8, -3, 79
DATA -53, 73, -17, 25, 62, -20, 20, 40, 61, -62, -32, -38, -138, -27, 22, -18, 41, -24, -30, 28, 78, -17, -30, -57, 39, -69, 76, 72, -104, 91, 100, -145, -96, 76, -31, 31, 42, -43, -27, -65
DATA 52, 53, 50, -19, -28, 37, 48, 10, -3, -71, 76, 3, 16, -24, -16, -71, -5, 49, -77, -13, -1, -5, -45, -21, 17, 5, -5, -465, -369, -74, 63, 37, 321, 102, 36, 37, 297, -51, -72, 100, 118
DATA -580, -13, -19, -95, -102, 64, -160, -420, -196, -115, 23, 3, 8, -24, 37, -34, 102, -43, -17, 13, -18, -14, 10, 64, -40, 66, -38, -69, 28, 24, 21, -46, 14, -38, -10, 2, 10, -40, -20, -4
DATA 19, 15, -10, 19, 3, -29, 9, -17, -21, -8, -1, -5, 5, -37, -1, -16, -24, 11, -29, -109, -108, -65, 35, -4, -75, -22, -50, 130, -21, 16, 124, 218, -81, 30, -11, -34, 2, 103, 17, 90, 7, 62
DATA -70, -21, 0, -26, -176, 80, -9, 22, 221, -44, 50, 78, -67, -34, 14, -40, 41, 14, -75, -48, 3, 31, -3, 57, 24, -1, -15, 74, 66, -39, 101, -96, -56, 77, -2, -18, 34, 55, -112, 61, -33, 20
DATA 35, -9, -3, 23, 44, -122, -23, -35, -15, -13, -46, 46, -60, 64, 31, -59, -9, 0, 11, -32, 66, -9, -5, 27, -87, 23, 8, 42, -28, -6, 26, 22, 22, -10, -21, 40, 38, -23, 6, 18, 9, 15, -17, 6
DATA -45, 37, 15, 10, -20, -37, 4, -7, 16, -28, -68, -55, -29, 19, 31, -29, -5, -25, -40, 16, -38, -43, 62, -19, 9, -19, 50, -70, -46, 61, 40, 19, -35, 20, 47, 10, 43, 80, -26, -13, -12, 1
DATA 18, -14, -7, -13, -32, 13, 37, -2, -20, 33, 15, 45, 19, 12, 21, -62, -44, -28, 13, 7, -65, -202, 4, 54, 119, -87, 81, 63, 34, 92, 14, 107, 14, 32, 28, 125, -7, -24, -94, -54, 5, -45
DATA -14, -34, 0, -17, 51, -1, 14, 16, -22, -7, -10, -40, -31, 18, -7, 17, 2, -34, 8, 27, 25, 24, 9, 56, -14, 28, -7, 27, -41, 48, 35, -28, -15, -33, 10, 25, 24, -28, 6, 13, 13, -19, -54, 51
DATA -16, 39, 2, -32, -7, 47, -64, 53, -87, 63, 43, -45, 6, 10, -79, -90, 69, -13, 53, 56, -16, -32, 30, -9, -7, -19, 21, 46, 6, -9, -30, 6, 45, -59, -12, 52, 71, 12, -40, -31, -41, 60, -7
DATA 5, 63, -25, -9, -79, 28, 21, 32, -15, -5, -49, 30, -14, 0, 36, -73, -21, 51, -17, 12, 7, -23, 39, -47, -17, 6, -16, 50, -5, 48, 7, 44, 70, -5, 6, 106, -9, 21, 109, -100, 71, -30, -53
DATA -85, 100, -13, 2, -74, -62, 11, 26, 13, -28, 23, -72, 19, 98, 31, -65, 33, -28, 17, 17, -55, -15, 97, 87, -14, 13, 57, 32, -75, -104, 72, -12, -20, -29, 38, 18, -9, 11, -6, -4, -17, 23
DATA 16, 31, 42, 27, 7, -2, 29, 8, 3, 21, 44, 3, 12, 4, -22, -1, 7, -3
DATA 4305, 2791, 4615, 3636, -1487, 5307, 4948, 5804, 9476, 6819, 6724, 7266, 3017, 3778, 842, 6157, 4954, 2229, 4015, 2504, 3904, 3819, 5433, 5040
DATA 34, -51, 41, -105, 38, 85, -3, -64, 65, 23, -74, -77, 8, -133, 111, 39, -183, -106, -33, 159, 101, 33, -57, -65, -61, 52, 102, -43, 41, 87, -266, 60, 108, -13, 23, -203, -10, -114, 70
DATA 105, -86, 66, 49, -65, -51, 112, 39, -109, -86, -71, -151, 195, 18, -90, 112, 23, 93, -13, -57, -39, -68, 81, -11, -8, 47, 34, -97, -28, 61, -345, 167, 31, -8, 76, 74, -83, -38, 119
DATA -110, 95, -77, 0, -130, 107, 82, -283, 67, -24, -23, 61, 68, -94, 50, 61, -198, -40
DATA -429, -2116, -4435, 3049

PostflopNNData:
DATA 0, 0, 0, 7, 10, 13, 121, 128, 128, 0, 0, 6, 34, 59, 83, 106, 128, 128, 39, 39, 39, 35, 44, 47, 47, 47, 47, 0, 0, 26, 62, 102, 128, 128, 128, 128, 0, 52, 128, 128, 128, 128, 128, 128
DATA 128
DATA 5, 8, 96, -3, -824, -10, -3, -95, 77, -93, 117, -4, 0, -12, 404, -98, -3, 5, 82, -64, 1, 103, -63, -1, 3, -81, 53, 51, -26, -295, 47, 86, -29, -17, 169, 0, -63, 14, -239, 68, -30, 0, 11
DATA 58, 101, -16, 15, -71, -11, -3, 5, -31, 0, 25, -1, -13, -13, -1, -1, -1, 0, 7, 4, 0, 1, 1, -4, 16, -14, 0, 0, 6, -2, -3, 0, -1, 2, -10, -3, -14, -7, 4, 7, 0, -48, 21, -2, 1, -36, 0, 4
DATA -7, 0, 14, 5, 0, 12, 13, -19, 11, -6, -39, 9, 30, 11, -8, 15, 4, -5, 1, -5, -20, 251, 35, -18, 16, 158, 8, 1, -67, 6, 10, -2, 14, -56, 27, 7, 73, 7, 24, -40, 1, 9, -29, 23, -14, -20, -2
DATA 11, 40, 11, 25, -152, 32, 45, -18, 45, -17, 0, 0, -45, 26, -52, 0, 5, 44, 42, 43, 24, -11, 99, -145, 0, 55, 66, 1, 4, -473, -212, 2, -19, -72, 11, 7, -72, -10, -70, -17, -5, 42, 68, 5
DATA 47, -60, 0, 42, 2, 14, 18, -28, -17, 5, -2, 2, -8, -27, 0, -43, 1026, -1, 14, 83, 0, -1140, -812, -420, -1, 117, 2, -78, 3, -19, -20, 1, -53, 0, 46, -1, 75, 407, 21, -5, -89, 31, 905
DATA 84, 14, -874, -24, 91, 34, 90, 1, -880, -26, -30, -92, -1, -337, -12, 13, -10, 55, -104, 2, 40, 1, 23, 79, -10, 2, -4, 0, 15, 4, -47, 0, -7, -472, 14, 2, -7, -2, 43, -7, 2, -660, -4
DATA -12, 8, 4, -52, -16, -3, 4, 0, -48, 73, -195, 15, 24, 1, 17, -12, 11, -18, -127, 5, -5, -83, -34, 12, 0, -2, -1, -23, -4, 2, 1, 1, -1, -9, -41, 1, 29, -7, -2, 60, 62, 1, -18, -29, 0, -6
DATA 30, 0, -17, -67, -2, -12, 1, 2, 5, 0, -16, -33, 0, 9, -14, -1, -14, 68, 7, 22, -158, 15, 0, -6, -1, -6, 0, -6, 0, 3, -3, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, -7, 0, -1, 1, -1, -1, -1, 1, 0
DATA 0, 0, 0, 0, 1, 1, 0, 5, 1, 0, 0, -7, 0, 1, 3, 1, 0, -205, 0, 9, -1, -1, -16, 0, -50, 1, -11, 53, 3, 2, 2, -1, -2, 4, 0, 179, -17, 0, 23, 14, -2, -6, -1119, -10, 1, -31, 4, -24, -1, -8
DATA 2, -2, 5, 1, 0, 20, -24, 13, 2, 14, -1, -27, 12, 3, -12, -52, 5, 3, -1, 7, -1, 0, 11, 0, 3, -7, 0, -3, -1, 0, 0, 0, 0, 0, 0, 1, -1, 4, 0, 0, 1, 1, 0, -1, -1, 3, 1, 1, 1, 0, -3, 0, 0, -1
DATA 9, -4, -2, 7, 0, -6, -5, -1, -1, -1, 1, 0, 0, 1, 0, 0, -45, 0, 5, -14, 0, 1, 0, 0, 1, -2, -1, -1, -2, -13, -4, -2, -2, -1, 0, 1, -1, -1, 1, 1, -1, 1, -7, 2, -7, 0, 0, -6, 2, -19, 0, -8
DATA 0, 6, 0, 2, -1, -149, 2, -218, 0, -7, -6, 0, -42, 0, 3, -5, 0, 4, 0, 0, 0, 2, 0, 0, 1, -2, 1, 0, 0, 1, 2, -2, 0, 0, 0, -5, 0, 0, -4, 1, -1, 0, 0, 1, 0, -4, -1, 27, 0, -11, 0, 1, -21
DATA -155, 3, -1, 0, 6, -19, 0, -63, 1, 30, -33, -2, -1, 0, 0, -2, 1, -1, -1, -1, -2, -18, -5, 1, 0, 3, 2, -6, -1, -1, 103, -2, 3, -10, 3, -7, -3, 0, 9, -9, -25, 2, 34, 1, -15, -27, -2, -7
DATA -224, 18, -30, 0, 3, 12, 0, -59, 0, 3, -2, -1, -4, 0, 0, 0, 1, -2, 1, 1, -2, -2, -11, 1, 1, 0, 0, 0, 1, 0, -3, -1, 1, 0, 1, -4, -3, 0, -3, 4, -8, -1, -9, 0, 2, -9, -3, 91, -155, 12, 0
DATA 0, -1, 4, 0, -13, 0, 3, 1, 0, 0, 0, 0, 0, 1, -1, 0, 0, -1, -1, -1, 0, 1, 1, -1, 0, 0, 0, -1, -1, 1, -4, 0, -2, -1, 0, 5, 1, -5, -1, 30, 0, -23, -4, -1, -3, -156, 2, 0, -1, -1, 12, 0
DATA -24, 0, 3, 2, -1, -1, 0, 0, 0, 0, 0, -14, 0, -1, -4, -3, 0, 1, 3, -2, 0, 0, -1, 1, 0, 1, -1, 0, -5, -1, 0, 5, 1, -5, -1, 20, 0, 13, -4, -2, -5, -114, 3
DATA 6263, 5556, 1532, 7376, 1976, -822, 6291, 12858, 1066, 1590, -1645, 1633, 1947, 9182, 6444, -570, 747, 5864, 1617, 4698, 2721, -5799, 17257, 10845, 5946, 11346, -10424, 608, 1085, 7287
DATA 7609, -359, 7103, 2490, 1392, 1649, 9427, 4608, 4928, 1282, 4213, 1803, 3097, 2979, 175, 1826, -20183, 6677
DATA -2, 22, -3, -16, 309, -15, 512, 7, -37, 2, 0, 1885, 1928, 240, 93, -7, 105, 3, 5, 0, 10, 105, 181, 135, 6, -2, -158, 165, 4, 2, 24, -2, 548, -8, 0, 2328, -12, 4, 4, 1, -85, 2454, -150
DATA -4, 1, -13, 16, 12, 278, 31, 14, -8, 394, -33, 469, 2, 0, 2, -1, 1812, 1955, 276, 115, -1, 143, 10, 4, -12, -4, 145, 146, 192, 5, 5, 240, 208, -5, 19, 12, 7, 448, 7, 1, 2170, -1, 8, 3
DATA 6, -71, 2370, -307, 14, -1, 29, -22, 16, 4, 127, 3, 21, 344, -4, 460, -28, -28, 8, 12, 1852, 1996, 321, 78, -9, 86, -5, -4, 11, 23, 46, 149, 212, 5, 9, 315, 218, -15, 29, -12, 31, 498
DATA -3, 4, 2391, -25, 15, 23, 10, -48, 2466, -118, 50, 1, -15, 30, 26, -1, -10, 1, 0, 349, -8, 538, 1, -1, 0, 1, 1799, 1891, 241, 179, 1, 65, 2, 2, 3, 0, 51, 195, 273, 1, 2, 117, 198, 0, 3
DATA 21, 2, 579, 3, 1, 2267, 0, 4, -1, 0, -57, 2415, -288, -1, -2, 0, -9, 1, -3, 11, -1, -6, 364, -13, 528, 5, -4, 1, 2, 1940, 1896, 273, 163, -1, 308, 8, -1, 5, 7, 45, 197, -60, 2, -1, 123
DATA 186, 0, 7, 34, 6, 511, 2, -1, 2310, 0, 0, -6, 0, -63, 2418, -368, -1, -1, -1, -6, 4, 0, 116, -1, 5, 317, 2, 546, -8, 2, -1, 1, 1784, 1918, 265, 199, 2, -9, -3, 6, 6, -5, 40, 232, 378, 1
DATA 8, 125, 218, 1, 5, 6, 0, 550, 4, 0, 2296, 3, 5, 1, 0, -69, 2429, -263, 2, -1, 8, -55, -7, -267, 35, 11, 13, 322, 15, 497, -5, -3, 3, 15, 1938, 1899, 249, 85, 3, 95, 4, 12, -5, 53, 56
DATA 193, 109, 2, 18, 189, 207, -9, 20, 18, 11, 439, 13, 5, 2305, 11, 11, 8, 6, -53, 2373, -233, 11, 1, -294, 8, -8, -3, -4, 8, 10, 365, 3, 565, 18, 66, 0, 8, 1965, 1868, 373, 121, 3, 240
DATA 28, 5, -1, 1, 92, 194, -44, -57, 4, 10, 212, -34, 60, 78, -4, 572, 21, 3, 2240, 9, -5, -18, 8, 69, 2353, -247, 1, -3, -1, -49, 8, 10, 169, 7, 50, 337, -15, 489, 17, 24, 5, 4, 1877, 2002
DATA 362, 224, -3, 115, 10, 0, 38, 0, 127, 201, 145, -2, 2, 23, 289, 122, 73, 56, 12, 559, 17, 2, 2301, -14, -44, 1, 6, -98, 2438, -92, 24, -2, 39, -9, -28, 85, 2, -3, -4, 332, -12, 512, 5
DATA -2, 3, 2, 1780, 1891, 317, 226, -1, -5, 8, 7, 29, -49, 76, 191, 480, 2, -3, 35, 222, -5, 22, 46, 0, 573, -4, -1, 2291, -17, -4, -2, 5, -105, 2432, -251, 18, 4, 250, -13, -6, -1, 22, 6
DATA -7, 341, -18, 487, -3, -8, 2, 5, 1914, 1900, 241, 110, 2, 110, 10, 3, -9, 6, 66, 154, 159, 2, 4, 165, 198, -5, 20, 17, 10, 452, 7, 2, 2306, -6, 4, 4, 5, -54, 2419, -185, 11, 2, -12, -19
DATA 13, -2, -16, -5, -3, 281, -24, 548, 3, -28, 4, 2, 1913, 1886, 247, 86, -4, -89, 22, 14, 8, 11, 175, 261, 473, 5, 20, -98, 282, -7, 19, 44, 2, 565, 6, 4, 2268, -9, 3, 10, 7, -5, 2364
DATA -198, 11, 8, -10, -30, 8, -1, 15, 0, 2, 333, -30, 499, 0, 11, 1, 4, 1890, 1941, 258, 183, 0, 154, 3, 12, 7, 4, 50, 168, 156, 1, 1, 71, 213, -1, 2, 58, 2, 505, 1, -2, 2309, 1, 2, -1, 0
DATA -74, 2437, -283, -3, 0, -6, -22, 0, -1, -112, 7, -8, 334, -21, 442, 1, -1, 3, 7, 1847, 1932, 239, 108, -2, 291, -1, 5, -6, 11, 82, 103, 244, 4, 7, 256, 198, -1, 33, 43, 3, 503, 9, 3
DATA 2327, -8, 10, 8, 6, -44, 2428, -332, 13, 0, -9, -25, 9
DATA 800, 17334, 15100, 9772, 61783, 7860, 73766, 13469, 6356, 21753, 13152, 255388, 262336, 49074, 26946, 22869, 22960, 13179, 15826, 12764, 9739, 18138, 39640, 37968, 24550, 19386, 21785
DATA 41114, 4308, 19056, 18448, 12184, 74986, 13453, 15388, 306604, 16151, 14969, 14904, 14951, 10087, 322953, -19135, 11075, 20046, 8081, 9857, 14336
DATA -13, -301, -15, -55, -20, -2, -83, -109, -101, -30, 19, -23, 12, 22, -7, -56, 5, 5, -14, 36, -23, -5, -11, -21, 40, 23, -16, -6, -25, 89, 47, -11, -8, -30, 13, -73, -8, 35, 26, -45, 16
DATA 19, -23, -64, 47, -13, 52, -317, 60, 46, -24, 7, 8, 41, -56, -55, -71, -4, -7, 18, -8, 98, 8, -20, -1, 83, 8, 51, 64, -21, -86, 40, 12, 61, 10, 15, 17, 22, 28, -20, -38, 10, -21, 26, 2
DATA -41, 8, 10, -4, -39, 36, -5, 42, 14, -71, 30, 31, -592, -139, -1380, -68, -398, 475, -229, 98, 109, -102, -9, -223, -259, 178, 116, 98, -46, 12, -255, 202, 13, -149, 225, -6, 17, 11, 7
DATA -14, 47, 8, 4, -15, 6, -6, -20, -26, 17, -26, 5, -36, 7, -11, 32, 12, -7, 13, 8, -378, -5, -42, 6, -57, -3, 0, 18, -29, -308, 425, 31, 104, -21, 2, -13, 30, -29, -66, 70, -199, -50, -5
DATA -18, 5, -12, -44, 3, -9, -11, -19, 18, 3, 12, -1, -14, -33, -278, 1, 1, 47, -161, 6, -27, 35, 10, -76, 25, -27, 35, -20, -23, -8, -21, -113, -7, -12, 3, 25, -22, 29, -21, -70, 39, 22
DATA 13, -9, -23, -33, 7, -55, 66, -211, -23, 141, 4, 33, 10, 52, -8, 27, -150, 206, 24, -11, -223, 37, -5, -25, -468, 81, -32, 11, 64, 48, -16, 31, 1095, -45, 28, 12, -18, -53, 185, -514, 5
DATA -36, 18, 47, 207, -37, -163, 29, 92, -49, 27, 122, -24, -114, 12, 1258, -46, 125, -41, 152, -70, -383, -2, 276, 656, -1322, 152, -544, -251, -711, -54, -1476, -368, 1595, -95, 749, 18
DATA 361, -1, 2002, 78, 511, -820, 564, 58, -379, 11, -63, 1113, -1831, 255, -1818, -251, -31, 59, -1956, -1259, 2212, -364, 1894, 545, 446, 424, 433, 18, 237, 10, 116, 6, -17, 19, 17, 301
DATA -401, 16, 18, -32, 29, -65, -29, 11, 59, -26, 49, -53, -106, 70, -32, 236, -18, 33, -20, -38, -67, 27, -92, 26, -21, 11, 39, -99, -7, -93, 28, -54, -8, 66, -63, 34, -25, 47, -154, -60
DATA 114, -4, -3, -28, -9, 7, 21, -88, 169, -11, -59, 8, -33, -15, -19, -107, -13, 40, 110, 59, 31, -78, 6, 22, 24, -28, -21, 21, 44, -13, -3, 44, 24, -122, -30, -22, -5, 10, 24, 3, -47, -89
DATA 7, 21, -105, 76, 51, -4, -246, -10, -1, 59, -25, 51, -18, 77, 231, -41, 106, 18, -4, 109, 56, 10, 20, -21, -86, 24, -32, -84, 15, -149, -6, -25, 17, -14, 111, -36, -11, 22, -14, 29, -23
DATA 10, 42, -48, 9, 41, -10, -44, -17, -21, -70, 76, 53, -5, 6, 10, 4, -4, 70, 15, 14, 16, -15, -6, -36, -85, -22, 4, -2, -86, -4, 13, 20, -12, 23, 44, -2, -9, 12, -28, -5, -1, 16, -39, -36
DATA -5, 10, -18, 7, 9, -4, -31, 14, -9, -18, 7, -28, -5, -133, 70, 43, -124, -83, -21, -9, -13, -993, 67, 32, -5, -40, 3, -66, 243, -127, -6, 24, 105, -46, 88, -29, -123, -47, 20, 19, 23
DATA -82, -4, 20, -21, -27, 28, 53, 52, -67, 10, -7, -436, -47, 55, -4, -396, 28, 35, 28, 93, -50, 26, -32, 821, -9, -11, -122, -123, 29, 88, 0, 26, 22, 98, 15, 15, 41, 42, 3, 3, -11, 152
DATA 25, 1, -11, 70, -604, 28, -82, -9, -316, -46, -10, 12, 1, -57, 38, 4, 51, -61, -32, -6, 18, -45, 42, 1, -2, 33, -29, 69, -7, -59, -63, -15, -23, -44, -8, 9, 59, 4, -35, 5, -54, -404
DATA -15, 6, -24, -356, -16, -13, 26, -9, -16, 5, -118, -9, 236, 9, -102, -18, 11, -3, -20, 5, -23, 0, -14, 35, 35, -100, -34, 33, -7, 22, 19, 0, 223, 125, -398, 29, -41, 3, -87, 13, -2, 16
DATA 0, -111, 201, 12, 22, -77, 27, -24, 9, -27, 20, -34, 40, 94, -36, 43, -38, 17, -5, -1, -6, -10, -30, 11, 36, -16, 31, 7, 15, -71, -59, -2, 19, -30, 2, 35, -8, 14, -102, -42, 55, -17, 73
DATA -31, -4, -54, 170, -21, 35, 7, -21, -59, -33, 91, -18, 36, -65, -66, -2, -73, 2, -20, 213, -227, 188, -1, 109, 0, 93, -65, 9, -20, 6, 98, -120, -4, -58, 2, 3, -26, -26, 1, -31, 10, 38
DATA -29, -268, 69, -80, 66, 38, 0, -20, -20, -92, -23, -47, -42, 72, -57, 69, 78, 14, 6, -5, 42, 1, -25, -46, 39, -60, 54, -452, 34, -27, 25, -58, 25, -40, 28, -28, -247, 376, 4, 92, -15, 9
DATA 16, 31, -27, -11, 56, -138, -29, -10, -15, -292, 25, -16, -9, -67, 44, 63, -9, -17, -208, 320, -24, 6, -40, 46, 63, -41, -9, 32, -13, -30, -21, 85, 37, -101, 327, 56, 4, -30, 13, -19
DATA -52, -99, 0, 44, 19, 73, 13, 52, -83, -64, -37, 89, -72, -134, 66, 4, 92, 1861, 23, 283, -875, 283, 15, -181, -60, 6, 935, -2358, 129, -1194, -382, -229, 167, -1657, -407, 2443, -449
DATA 1431, 1145, 313, 200, 57, -88, -18, 6, 10, 11, -63, -33, -12, 23, -37, 0, -27, -76, -1, 5, -35, -58, 17, 31, 67, 2, 41, -24, -276, -42, 0, 4, -63, 7, -48, -11, 0, -125, 184, -2, 11, -19
DATA -29, -34, 14, -8, 12, 5, -40, 17, 64, -43, 60, -123, 0, -12, 10, 6, -9, -13, 32, 39, -63, 16, -40, -62, 61, 9, 18, -68, -4, -41, 26, -43, 81, -66, -299, 153, 28, 21, -83, 40, 4, 17, -35
DATA -151, 217, -3, 23, 7, 32, -50, 11, -16, 91, -10, -52, 15, 46, 38, 10, -26, -23, 1, -4, 13, 39, -53, -4, -12, 3, -13, -27, -17, -9, 3, 9, 32, 20, -31, -3, 15, -13, 30, 2094, 5, 291, -992
DATA 337, 28, -80, -45, -84, 1112, -2297, 162, -1443, -1072, -144, 311, -1782, -831, 2533, -372, 1656, 1160, 319, 122, -48, 8, 10, 25, -3, -4, -22, 27, -37, -58, -38, 28, -47, 6, 11, -20
DATA -30, 27, 13, -11, -19, -33, -23, 0, 50, 94, 50, 2, -20, -14, 69, 1, -5, 11, -22, -28, 9, 26, 18, -39, -35, 17, 4, -34, -1, 13, -56, 71, 141, 62, -15, -4, 73, 21, 97, 6, -51, 98, -104
DATA -43, -157, 125, 30, 95, 3, 73, -6, 7, 307, -7, -145, 46, -16, -39, -3, -13, 0, 7, -20, -36, -19, -12, 10, -5, 5, -3, -3, -8, 0, -6, -8, 8, -7, -2, 10, 42, 40, -9, -10, 12, -10, 40, 10
DATA 2, 31, -10, 31, -18, -14, 25, 7, -5, 8, 25, -4, 48, -9, -28, 18, -13, 33, -71, 15, -11, -9, -14, 53, -33, 11, 7, -6, -23, -21, -140, -10, 26, -2, -119, 18, -35, 47, 1, -69, 29
DATA 1397, 5480, 2661, 3305, 4422, 4292, 3798, 4694, 3307, 4554, 3308, 6150, 4175, -4611, 2900, 2886, 1318, 344, 10918, 4199, 6261, 6999, 2732, 6138
DATA -10, -12, -1866, 1682, -30, 73, 18, 1, 0, 8, 12, -1211, 0, 315, 41, 297, 8, 48, -958, 116, 0, -17, 98, -45, -2, 42, -67, -42, 7, 124, -6, 15, 6, -56, 80, 212, 4, 15, -766, -961, -1, -24
DATA 24, 276, -1, -17, 314, -53, 1, 2, 102, 178, 1, 53, 164, 1410, -2, -24, -129, -165, -5, -17, -46, -128, 2, 1, -118, 91, 1, -8, -44, 1235, 0, 0, 105, -262, 0, -77, 87, 74, -4, -20, -677
DATA -855, 0, -23, -94, -182, -3, -3, 26, -14, 16, -27, 7, -31
DATA 415, -3015, -1742, -1690
