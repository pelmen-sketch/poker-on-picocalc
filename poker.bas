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
DATA 0, 0, 4, 14, 32, 42, 49, 113, 128, 0, 0, 4, 84, 103, 110, 123, 128, 128, 0, 4, 54, 93, 128, 128, 128, 128, 128, 0, 0, 12, 57, 75, 95, 128, 128, 128
DATA -164, 14, -89, -85, 114, -46, 5, -10, 6, 142, 64, -103, 38, -96, 137, 25, 121, 88, -58, 136, 80, 121, -84, -104, -3, -65, 270, 63, -2, -32, -129, -12, 43, 28, 112, 127, -54, 79, -114, 3
DATA -59, -2, 23, -48, -12, 61, -110, 152, 6, -17, 6, 5, -6, 10, -7, -77, -13, 12, 43, 3, 12, -11, 2, 63, -2, 7, 12, -1, -2, 2, 14, -5, 6, 13, 0, 38, 95, 3, 1, 0, -1, 32, 13, -62, 2, 1, -2
DATA -9, -21, -12, 5, 7, 39, -8, 2, 1, 102, 0, 65, 33, -55, 97, -265, 31, -24, -45, 37, 69, 67, -79, -95, -79, 12, -22, 67, -24, -65, 92, 68, -11, 77, 10, 60, 43, 50, -44, 4, 111, -161, 90
DATA -14, 26, -38, 38, 10, -579, -8, -78, -68, 103, 137, 5, -83, 15, -27, -24, -20, -65, 31, -71, 33, 59, 5, -30, 40, -16, -69, 23, -14, -41, 10, 27, -32, -8, 5, -62, 26, -21, -52, -34, -38
DATA 19, 95, -18, 20, -5, 5, 63, -48, -68, 45, 22, 7, 51, 72, 22, -17, -34, -59, 34, 16, -22, 54, -11, 20, -32, 136, 223, 34, 44, 15, 16, 40, 18, -63, 71, 83, -6, 3, 10, 108, 83, -14, -115
DATA 21, 39, -55, -44, 28, 91, 9, 55, 55, -38, 61, -25, -49, -32, -4, 52, 73, 4, 80, -78, 38, -70, 5, -73, 56, 13, 0, 29, -1, 2, -1, -1, -1, 0, 19, 0, 2, 0, 0, -1, 0, -16, 0, -1, 0, 0, 0, 0
DATA -3, 0, -1, 1, 0, -1, 1, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 4, 0, 0, -1, -24, -18, -2, 84, 9, -18, -4, -11, -1, -7, 18, -3, 9, 9, 18, 13, 2, 5, -7, -11, 7, -9, -12, -17
DATA -11, -28, -20, -27, -4, -1, -1, 3, 3, 2, -7, 37, 2, -40, 2, -3, -4, -2, 3, -7, -1, 24, 3, -22, 4, -35, -4, 15, 0, -7, 0, 1, -8, -4, 73, -9, -11, 2, 4, 15, -2, -11, 1, -3, 0, 1, -11, -4
DATA 6, 4, -4, 2, -16, -3, -1, 6, 0, -10, 0, 7, 3, -7, 3, -1, 1, 0, 0, 0, 14, 4, 1, -19, 6, -62, -6, 1, 1, -4, -1, 7, -51, 4, 24, -15, -5, 3, 4, -12, -1, -4, -4, -3, 2, 0, 5, 4, -5, -7, -4
DATA -6, -13, -1, 0, -9, 1, 0, 7, 3, 5, -6, -17, 0, 0, -1, 0, -2, -4, -3, 1, -19, 3, 8, -2, 19, 3, -3, 0, 9, 10, -5, 81, -1, -2, 3, 3, -7, 3, -4, -1, -4, 1, 0, -11, 0, 2, -3, -5, -3, -2, 0
DATA 1, -4, 1, -26, 10, 6, 2, -6, 7, 0, -2, -1, -1, 1, 4, 2, 0, -9
DATA -4667, 2778, 3829, 3062, -535, -3024, 6894, 3535, 967, -1404, 8165, -1413, 4113, 2366, 10990, 4581, -3452, 995, -586, -8024, 6055, 4632, -514, 6702, 6919, 9844, -2555, 2818, 2474, 7414
DATA -318, 2248, 4779, 1176, 7435, 6681, 5234, -3925, 1763, 7819, -5671, 10305, 7200, 9519, 8586, 6264, 11816, -8016
DATA 111, 10, 34, 55, 55, 121, 215, -38, -35, -56, 6, 122, -81, 66, 181, -19, 34, -12, 37, 217, 50, 202, 8, 119, -44, 57, 272, -11, -13, 104, 2, 1, 178, -45, 19, -16, 52, 33, -29, 673, 124
DATA 222, 95, 166, -48, -11, 286, 104, 92, -5, -35, -26, 121, 68, 215, 35, -14, -18, -21, 129, 10, 185, 169, -18, -40, -31, -42, 163, 78, 32, 5, 12, 24, -16, 15, -31, -13, 206, 216, 1, 279
DATA 13, 62, 51, 108, -33, 28, 672, 291, -39, 197, 71, 1, 40, 340, 108, 110, -8, 18, -10, 71, 80, 233, 0, -15, -7, 6, 105, -17, 100, 196, -9, 45, 15, 39, 192, 108, 123, 31, 122, -17, 6, 195
DATA 9, 5, 77, 16, 4, 195, -9, 15, 29, 63, 24, -8, 652, 11, 164, 104, 139, -7, 26, 219, 122, 156, -11, 49, -6, 112, 104, 253, 48, -15, 90, -27, 157, 53, 77, 60, -16, 33, 36, 34, 251, 124
DATA 129, 29, 117, 40, 0, 120, 37, 27, 118, 109, 24, 227, 32, 20, 3, 48, 64, 8, 635, 94, 131, 45, 80, -7, -15, 173, 155, 99, -30, 17, -2, 105, 65, 247, 3, 8, 14, -2, 87, -1, 119, 178, 4, 9
DATA 8, 5, 207, 104, 106, 13, 93, 0, 10, 149, 4, 2, 94, 95, 3, 225, 2, 25, 38, 67, 5, 14, 679, 39, 149, 101, 114, -2, 12, 250, 141, 148, -4, -35, -86, 138, 83, 235, 14, 10, -30, -11, 148, 5
DATA 160, 160, -13, -18, -36, -30, 207, 100, 13, 29, 57, 15, -2, 2, -23, 5, 172, 148, -7, 271, 15, 55, 57, 95, -59, 20, 659, 192, 46, 159, 71, -4, 44, 325, 146, 93, -29, 29, -5, 113, 61, 261
DATA 10, -21, 18, -8, 118, -7, 123, 182, 0, 15, 3, 18, 216, 99, 105, 4, 64, 6, 7, 90, 7, 5, 130, 124, 1, 212, 5, 27, 26, 96, 1, 13, 687, 53, 121, 59, 101, -6, 16, 275, 117, 67, -1, 84, -19
DATA 105, 80, 216, 11, -1, 103, -16, 154, 37, 100, 123, 14, 31, 64, 49, 281, 87, 145, 23, 59, 8, -6, 205, 15, 27, 75, 93, 6, 245, 23, 25, 15, 43, 37, 12, 662, 111, 23, 71, 116, -24, 8, 153
DATA 142, 72, -1, 8, 3, 48, 43, 266, 16, -3, 50, -6, 107, 6, 150, 134, 5, -32, -24, 22, 257, 72, 79, 19, 89, -4, 63, 84, -37, -3, 94, 205, 4, 197, 8, 56, 1, 116, 2, 62, 698, 271, 95, -3, 85
DATA 0, 3, 251, 140, 85, -5, 70, 8, 115, 130, 231, 15, -5, 78, 9, 174, 24, 76, 94, 2, 45, 54, 70, 307, 73, 129, 25, 13, 14, 9, 148, 9, 15, 3, 101, 24, 179, 5, -29, 27, 38, 26, 62, 635, 106
DATA 60, 36, 120, 3, 21, 146, 157, 120, -3, 41, 3, 130, 48, 234, 24, 7, 102, -1, 140, 39, 80, 160, -10, 32, 38, 55, 279, 124, 105, 56, 45, -65, 30, 84, 6, 7, 48, 84, 11, 194, 66, 68, 5, 22
DATA 33, 3, 649, 131, 98, 30, 66, -1, 16, 120, 133
DATA 23338, 9992, 17297, 10719, 21779, 21060, 41589, 12461, 8319, 14563, 9363, 23705, 14797, 24781, 29867, 10697, 17556, 12743, 14751, 41738, 22146, 26945, 12702, 18865, 13453, 17082, 27219
DATA 13076, 15345, 19214, 23023, 12810, 36488, 16669, 17310, 16330, 17174, 16588, 13575, 97354, 19590, 22587, 15808, 25965, 14339, 16433, 35347, 27218
DATA -24, 44, 46, -27, 69, 20, 6, 23, -79, 95, 65, -49, 36, -12, 74, 112, -56, 2, 42, -22, 97, -103, 44, -13, -1, 2, -8, 13, -22, -25, 2, -2, 4, 5, 7, -47, -2, 21, -2, 14, -35, 45, 20, 7
DATA -18, 12, -15, -8, -92, 65, 10, -9, 21, 15, 47, 169, -22, 75, 69, -35, 108, -95, 93, 59, -21, 125, 17, 33, -10, -104, -7, -12, -8, 29, 18, -21, 3, 30, -17, 26, -36, 41, 32, -47, 58, -39
DATA 26, 68, -36, 22, 58, 11, 33, -36, -15, -17, 25, -88, 79, -26, 97, -96, -23, -43, -92, -73, -81, -2, -87, 119, -89, -103, 18, -44, 83, 23, 29, 161, -4, -71, -70, 89, 43, -32, 57, -2, 93
DATA 81, -26, 70, 73, -98, 110, -14, 124, -24, -32, 28, 22, 22, 18, -41, -37, 1, 197, 13, 222, -12, 310, 107, 54, 40, -105, -116, -101, -90, -273, 242, -263, 136, -42, -148, 66, 60, 275, 221
DATA 141, -102, -18, -30, -76, 57, 32, 70, -21, 17, -9, 0, 14, 29, -2, -23, -24, -38, -12, 4, -21, -34, 58, -59, 49, 12, 6, -49, -8, 15, 28, 58, 26, 18, 63, -17, -12, -11, -13, 27, -32, -15
DATA -22, -6, 7, 0, -25, 16, 8, -2, 136, -62, -8, -57, 89, -289, -62, -110, -59, -14, 26, 184, -47, 93, -44, 57, 165, -56, -159, -99, 47, 91, -116, -45, -8, 8, 39, 38, 8, 5, -17, -1, -10, 13
DATA -20, -8, 14, 1, -3, 19, -27, 21, 8, -27, 6, -6, -15, -14, -18, -28, 32, 3, 127, 56, -14, 61, -74, 22, -10, -50, -4, 5, -9, 78, -28, 1, 14, -8, 87, -82, 52, 24, -22, 36, -47, 29, -6, -59
DATA 78, 55, 43, 12, 84, -46, 115, 5, 71, 75, -19, -66, 37, -39, -76, -211, -7, 54, 38, -24, 50, 20, 133, 14, 147, 20, -64, -124, -87, 102, -61, 189, -162, -45, -10, -45, 68, 1, 170, 136
DATA -65, 7, 9, -94, -31, 66, -55, -78, -45, -20, 77, -70, -76, 38, -51, 31, -76, -20, 24, -25, -61, -84, -91, 32, -27, -39, 42, 6, -5, 22, -21, -42, 2, -17, -25, -23, -44, -71, -37, -19, 14
DATA 11, -31, 7, -1, 20, 11, 23, -59, -8, 72, 45, -162, -40, -78, -297, 77, -91, 32, 80, 66, 221, 31, -22, 79, -58, 35, 28, -48, -109, -134, -7, -99, 102, 56, -30, -34, -70, -30, -214, 2
DATA -198, 9, -62, -64, 69, -4, 65, -27, -115, 95, -78, -84, -69, -101, 68, 27, -4, -97, 49, 31, 1, 37, 25, 76, 74, -20, 58, 62, -95, 129, -66, 106, -72, -69, 31, 43, 36, -9, -64, -37, 15
DATA 95, 49, -116, -207, -115, -178, -130, -97, 130, -43, -20, 464, -37, 70, 37, -180, 186, -99, -135, -123, -137, 88, -201, 238, 56, -53, 6, 0, 3, -37, -37, -31, 32, -127, -85, 36, -101, 98
DATA -211, -35, 53, -22, -75, -63, -27, 100, -8, 71, -136, 66, -7, -9, -90, 34, 117, 46, 38, 53, -9, -41, 111, -94, 58, 9, -2, 76, 29, 13, -54, -191, 3, 34, -72, -20, 7, 21, 36, 42, 34, 24
DATA -24, 17, 63, -33, 30, -47, 17, 48, -11, -9, 23, 15, 42, -89, 37, -7, 6, 47, 46, -14, 107, 63, -2, 110, -93, -30, -37, -112, -62, 109, -43, 108, -46, -37, 68, 58, 107, 121, -32, 34, -3
DATA 14, 15, 45, -18, -7, -16, 0, 34, 10, 39, 1, 49, 15, -8, 40, 36, -26, 33, 48, -31, -74, -15, 23, -27, 20, 13, 8, -2, 13, -70, 83, -6, -55, -25, -32, 79, -95, -68, 164, -14, 49, -32, 40
DATA 3, -52, -87, -39, -5, -44, 35, -82, -38, -165, 14, -128, 68, 27, 20, 250, 69, -74, 10, -1, -55, 38, 29, -74, -117, -154, 16, -128, -15, 25, 3, -22, -50, -27, -39, 22, 38, 45, 24, -31
DATA 32, -32, 46, -56, -23, 22, 30, -14, -61, -22, -44, -46, -43, -14, -14, 56, -58, 9, 16, 25, 43, 54, 60, 6, 57, -57, 54, -21, -39, 14, 50, 8, 19, -66, -5, 16, 102, -20, 43, -81, 65, 41
DATA -156, -65, -68, -186, -287, 64, -67, 107, -159, -30, 52, -30, -97, 2, 68, 274, -34, -25, 40, -114, 19, 135, 86, 123, 91, 12, -130, -51, 13, 35, -92, 222, -72, 120, -19, -86, 60, 3, 187
DATA 4, 48, -8, -36, -6, 24, -16, -30, -25, 33, 37, 27, 34, 62, -60, 89, 32, 36, 68, -40, -42, 10, -6, -24, -83, 25, 2, 75, -61, 217, -99, 306, 202, 6, -50, -154, -164, -162, 41, -130, 99
DATA -217, -7, 56, -24, 51, 150, 298, 230, 163, -19, -15, 19, -61, 21, -48, 2, -4, -8, 57, 46, 8, 53, 66, -19, 28, -55, 37, 29, -21, -21, -28, -46, 23, 48, 13, 1, 12, -38, -42, -90, -36, -16
DATA 40, -23, -14, -17, 83, -24, -73, 13, 9, 44, 13, 3, -101, -32, -38, -46, -25, 49, -4, -27, 7, -57, -20, -20, 12, 25, -3, 0, 56, -11, -1, 34, 19, 3, -6, 24, -62, -18, 4, -22, 29, -21, 10
DATA 42, 60, 111, -9, 47, -37, -78, -119, -2, -121, 109, -137, 74, -51, -56, -33, 26, 71, 139, 51, 41, 20, 11, -137, 19, -40, -144, 33, -129, 70, 50, 72, 114, 32, 33, 60, -77, 36, -55, -35
DATA -24, -84, -48, 41, 52, -6, -29, 26, 56, 51, 55, 49, 63, -61, -20, 19, -17, -52, 107, 23, 62, -23, -19, 59, 35, 41, 30, 18, 32, 166, 1, 552, 69, 660, 481, 171, 71, -570, -433, -284, -159
DATA -589, 594, -621, 576, -154, -225, 489, 591, 718, 607, 389, -534, -25, -35, -49, 268, -66, 89, 188, 39, 13, -97, -101, 33, 29, -12, -58, -57, -28, 13, 74, -96, 110, -227, 76, 187, -43, 7
DATA 58, 16, 65, 113, -37, 16, -51, -491, -506, 45, -159, -92, -613, 701, -42, -108, 52, -19, 83, -44, 124, -9, 113, -18, -61, -75, 79, -22, -137, -110, -41, -209, -348, 118, -44, -1, -225
DATA -58, 126, 111, -133, 10, 108, 265, 42, 174, -60, 76, 14, 33, -36, -12, -5, 8, 31, 36, 20, 4, 35, -43, -36, 84, 32, 95, 2, 55, 14, -71, -7, -9, -30, 20, -26, 27, -97, -32, -28, 23, 58
DATA 27, -16, -47, 59, -60, 17, -29, -2, 60, -15, 45, -52, 0, -9, 15, -6, 7, -26, 41, -49, -36, -62, -57, 3, -54, -70, 36, 58, -67, -71, 52, 75, 44, -41, 2, -16, -53, -7, 21, 126, 22, -47
DATA -40, 86, -27, -211, -29, -17, -97, -186, -63, -115, 162, -133, 65, 26, -97, -180, -80, 68, 227, -44, 16, 82, -66, -97, -56, -49, -80, -59, -47, -6, -66, -44, 197, -81, 156, -44, -11
DATA 120, -116, -101, -53, -48, 25, -41, 3
DATA 2815, 5442, 5711, 4595, 4105, 1401, 3423, 4138, 5006, 2456, 503, 3350, 8229, 2637, 829, 6009, 5039, 8395, 4339, 4451, 3745, 3436, 3310, 4290
DATA 13, 105, -751, 231, -35, 177, 227, -213, 1, -1, -507, -90, 27, -187, -25, -142, -49, 32, -596, 39, 8, -141, -293, -88, 6, -174, 9, -257, -2, -22, 17, -231, -25, 4, 388, 105, 26, 111, 98
DATA -157, 3, 66, 25, -234, 6, -83, 50, 662, -18, 24, 408, 17, -12, 20, -644, 235, -7, 77, 79, -316, -1, -53, -356, -146, -26, 73, -76, 490, 49, 72, 320, -77, -17, -82, -105, -299, -11, 49
DATA -463, -173, 43, -73, -487, 19, 25, 317, -835, 9, 1, -204, -481, -39, 3, -263, 315, 69
DATA -1375, 996, -24065, 11750

PostflopNNData:
DATA 0, 0, 13, 41, 53, 72, 120, 128, 128, 14, 18, 24, 32, 40, 46, 50, 54, 58, 48, 45, 46, 51, 58, 65, 71, 75, 78, 0, 1, 39, 79, 116, 128, 128, 128, 128, 0, 52, 128, 128, 128, 128, 128, 128
DATA 128
DATA 84, -74, -50, -23, -30, 73, 35, 39, 74, 39, -44, -13, 71, 98, -51, 24, 6, -55, -23, 2, 2, -48, -50, -72, -21, 52, -15, -10, 97, -9, -2, -89, 28, -42, -85, -4, -7, -61, -11, -31, -58
DATA -81, 53, 12, 0, -46, 28, 13, 1, 20, 0, 16, -46, 4, 5, -21, 0, 37, 38, 22, 21, -28, -31, 20, 24, 1, -3, -16, 10, 26, -13, 15, 39, 0, 26, 0, 2, 14, -5, 18, -1, 36, -38, -5, -27, -38, 20
DATA 13, -21, -5, 35, -22, 4, 5, 0, 14, -19, -25, -4, 22, -13, 23, -10, -4, -4, 33, -22, -4, -13, -1, -8, -36, -8, -29, -8, -44, -17, 11, 21, -29, -110, 36, -6, 11, 1, 25, 10, -15, 26, 5, 12
DATA 8, -4, 24, -4, 24, -4, 11, -37, -7, -2, 4, 7, 13, -31, 1, 1, 15, 48, 12, 47, 19, -73, 1, 54, -24, -8, -114, 82, -10, -100, -30, 21, 26, -2, 9, -12, -22, -93, 4, -170, -9, -1, -37, -43
DATA 52, -28, -41, -60, -41, 89, -35, -15, 17, 13, -8, -57, 6, 36, 41, 12, 47, 1, 9, -15, 16, -14, -38, -228, 13, 20, -7, 5, -8, -7, -7, -40, -5, 103, -1, -56, 216, -74, -18, -2, 54, -7, -62
DATA 16, 0, -6, 383, 364, 26, -49, 56, 0, 305, -1, 52, -42, -2, 69, 51, 52, 16, -423, -69, 70, -10, 28, -4, 18, -69, -37, 63, 1, 0, 23, 89, -109, 33, 32, -27, -2, 54, 128, 89, -2, -40, -1
DATA -10, -57, -20, 75, -55, 111, -9, -33, -10, -5, 97, 98, 207, 15, 17, 91, 18, 144, 19, -62, -42, 89, 166, -1, 32, -11, -99, 9, 29, 22, 13, 36, 3, 3, 14, 10, -43, 54, -23, 4, -23, 1, -46
DATA 29, -57, 99, 11, 4, -18, 12, 14, -50, -40, -20, -4, 56, -2, 0, -35, -32, -37, -10, 3, -49, -21, -38, -102, -26, 12, -23, -19, 0, -14, 23, 75, -1, -3, -5, 10, 24, 1, -2, 48, 1, -2, -6
DATA -4, -3, -4, 0, 0, 26, 39, 18, -1, 6, -1, -6, 2, 6, -1, 7, 38, 0, 0, 0, 21, 5, 1, -4, 1, 3, 2, 4, 2, 0, 0, 11, -22, 0, -2, 0, -10, 1, -3, 24, -12, 17, -12, 18, 5, -10, -8, 16, -47, 3
DATA -53, -4, 4, -2, -42, 0, 40, 20, -19, 10, -1, -87, -5, -328, 16, 22, 3, 2, -41, 33, -16, -144, -2, 2, -10, 0, -3, -21, 7, -11, 30, 1, 17, 2, 54, -1, -2, -12, -7, 7, 7, -1, 16, 4, 3, 7, 8
DATA -1, 3, 4, 2, -7, -22, 0, 2, 3, 5, 2, 3, 2, -7, -9, -12, -6, -1, 0, 18, 1, 11, 9, 0, 17, 3, 9, -2, 7, -5, -3, 12, 0, -3, 1, -9, -3, -6, 4, 0, -13, 14, 3, 5, 7, -7, 43, -74, 1, -11, 2, 5
DATA 13, 35, 3, -2, -13, 11, 2, 1, 3, 15, 1, 20, -7, -1, 0, 21, 14, 16, -12, 1, -13, 2, 2, -3, -8, -3, 5, -35, 1, 1, 3, -7, 3, -6, 18, 14, 3, -6, 1, -33, -7, 6, -7, -32, -12, -6, -6, 8, 10
DATA -56, -3, -17, -18, 41, -4, -11, -2, -4, 10, 11, -5, 2, 1, -25, -4, -2, -10, 6, 56, -3, 6, 4, -21, 9, 16, -17, 0, -4, -9, 0, -18, -9, 13, 30, 21, 19, -2, -77, 22, 12, 18, 3, -15, -17, 9
DATA 43, 3, -58, -11, -4, 0, 36, -3, 6, 7, 11, 2, 88, -28, -4, -1, -2, -37, 29, 72, 0, 32, 13, 21, -9, 2, -13, 3, -24, 0, -9, 4, -37, -15, 6, -26, -40, 34, -13, -11, 51, -16, 7, 4, 4, -7, 2
DATA -2, 1, 2, -52, -9, -6, 2, 27, 2, 2, 2, 0, -14, 21, -3, -1, 0, 3, 6, 8, 26, 4, -81, -1, 32, 1, 11, -5, 28, 2, -1, -1, -17, 1, -5, 1, 2, -19, -10, -1, -5, 16, 4, -16, 5, -33, 10, -1, -5
DATA -5, 6, 23, -5, -10, -7, 8, 1, -2, 1, -3, -3, 56, -11, 1, 1, 18, 28, -14, 0, 4, -3, 1, 24, 2, -7, -1, -1, 11, 0, -1, 5, 3, 3, -5, 0, -22, -8, 1, 3, -68, -1, -10, 4, 32, 6, -8, -6, -1, 3
DATA -14, -4, 4, 0, 7, 4, 0, 59, 4, -2, 31, 0, 1, 0, -5, 4, -2, -10, 2, 13, -5, 21, -2, 0, -1, 8, -6, 0, 0, -6, -5
DATA 3968, 4462, 8187, 5064, 3315, 4609, 1911, 4272, 4290, 5883, 6300, 1749, 3569, 8903, 8180, 7059, 3425, 4833, 1911, -705, 8835, 10602, 6252, 5069, 7028, 7043, 5342, 6901, 2729, 5347, 6497
DATA 5944, 8790, 4400, 4879, 5207, 6137, 9793, 6972, 9206, 5256, 4188, 2803, 3525, 1559, 8104, -2201, 4433
DATA -17, 29, 21, 3, 3, -5, 86, 12, 7, 13, -36, -6, -16, 52, 25, 18, 12, -4, 3, 132, -4, 7, 25, 35, 138, 8, 2, -60, 7, 262, 253, 10, 4, -42, -24, 162, -7, 26, 25, 168, -9, 116, 10, -25, 357
DATA 24, 5, 14, 2, 19, 22, -35, -10, 7, 160, -51, 35, 24, 1, 4, 28, 55, -9, 4, 6, 9, 18, 143, 39, -38, 10, 71, 188, 32, 28, 11, 17, 162, 235, 9, 1, -17, -27, 95, -70, 22, -9, 85, 23, 58, 3
DATA -4, 384, 22, 15, 29, 36, 12, -10, -20, -14, 10, 100, -53, 27, 2, -27, -14, 13, 32, 43, 8, -46, -22, 13, 137, 21, 75, -1, 40, 205, -3, 42, -44, 2, 237, 156, 49, -31, 24, -38, 128, 33, 11
DATA 17, 84, -2, 27, 13, -4, 369, 37, 14, 17, 21, 40, 0, -18, 0, 20, 91, -26, 2, 11, -7, -34, 6, 20, 5, 9, 3, 0, 3, 151, 7, 0, 6, 32, 126, 1, 5, -38, 1, 308, 271, -6, 2, 0, 1, 181, -6, 17
DATA -2, 109, 6, 34, 10, -6, 360, 14, 6, 12, 19, 17, 8, -52, 2, 22, 71, -3, 5, 23, -9, -8, 9, 36, 5, 17, 7, -4, -2, 160, 1, -2, 15, 22, -6, -2, 0, -47, 1, 259, 281, -5, 2, -22, 0, 173, 2, 14
DATA 20, 135, 17, 16, 9, -13, 378, -6, 8, 4, 39, 9, -6, -57, 12, 7, 96, -23, 14, 1, 8, -7, 22, 27, 0, 0, 8, -5, -4, 175, 18, 0, -7, 52, 280, -3, 29, -25, -8, 241, 249, 8, 5, 36, -3, 172, 0
DATA 19, 7, 163, 11, 15, 11, -7, 365, 39, 1, 2, 25, 14, -16, -16, 11, 38, 106, -28, 37, 8, 19, -18, 25, 11, 41, 16, -3, -10, 22, 195, -3, -34, 19, 77, 169, 16, 18, -24, 7, 248, 194, -6, 18
DATA 16, 27, 112, 109, 21, 14, 128, -13, 35, 24, 8, 382, 36, 24, 5, 8, 67, 29, 18, 18, 41, 73, -21, -20, 31, 11, -43, 29, 34, -9, -39, 3, 1, -17, 125, 9, -16, 48, 25, -266, -11, -44, -23
DATA -22, 293, 280, -46, 14, -73, 60, 175, -30, -7, -10, 161, 41, 45, -1, 52, 371, 18, 25, 18, 23, 25, -20, -30, -46, 42, 157, 31, 9, 38, -36, -14, 14, -16, -11, 64, 78, 82, -5, 109, 39, 122
DATA 23, -36, 126, 44, 49, -56, 15, 245, 221, -44, -29, -17, -117, 109, -17, -7, 18, 84, 17, 12, 13, 21, 370, 11, 20, 32, 34, -4, 30, -75, 1, 18, 104, 20, 5, 6, -9, -5, 26, 27, -4, 7, 1, -15
DATA -1, 137, 18, 0, -16, -2, 172, -7, 33, -48, 3, 266, 260, 13, -1, -9, -17, 161, -68, 4, -11, 88, 5, 8, -16, 4, 355, 13, 4, 16, 41, 7, -2, -5, 10, 6, 76, -60, 2, 25, 20, -1, -2, 41, 30, 10
DATA -7, 0, 13, 194, 2, -9, 28, 82, 183, 16, 25, -33, -1, 171, 214, -7, 4, 7, 12, 96, -5, 18, -13, 95, 23, 41, 23, -17, 365, 13, 7, 18, 4, 26, 38, -42, 9, -20, 88, -13, 23, -1, -16, 8, 3, 59
DATA 8, -21, -2, -14, 3, 142, 18, 9, 18, 89, 220, -15, 7, -33, 4, 256, 224, 7, -6, -22, -4, 152, -24, 16, -1, 145, 7, 119, -1, -18, 376, 55, 0, 11, 25, 24, 12, -65, 12, 34, 81, 0, -1, 11
DATA -11, -8, 6, 5, 9, 14, 8, 7, -2, 143, 4, -4, 10, -17, 126, 13, 17, -34, -7, 275, 266, 8, -6, -16, -1, 142, -1, 21, 7, 137, 5, -8, 9, -16, 366, -16, 11, -2, 16, 31, -6, -10, 11, -24, 110
DATA -54, 2, -12, 2, -20, -12, 22, 14, -8, 14, 9, 24, 148, 7, -7, 15, 52, 257, -16, 32, -102, 0, 158, 254, -1, 12, 5, 14, 77, -4, 9, 4, 165, 20, 13, -12, 2, 407, 42, 7, 9
DATA 14219, 13740, 12362, 12681, 11826, 12856, 26827, 8993, 12997, 12030, 12573, 8661, 11448, 17757, 18955, 14396, 12397, 10112, 15471, 24834, 16997, 11006, 13294, 15064, 35013, 13708, 13043
DATA 13297, 14333, 39212, 38385, 11890, 13464, 11735, 11944, 26043, 11701, 16684, 11471, 26214, 13771, 14093, 12433, 10671, 60420, 17267, 9118, 12186
DATA -39, -8, 15, 8, -28, 60, 6, 34, 24, 21, -17, -29, -107, -28, -12, 12, 21, 13, -12, -32, -9, -16, -34, 34, 120, 33, -14, -28, -63, 10, -35, 25, -22, -89, 54, 6, 105, 28, 29, -91, 123, 46
DATA -22, -16, 12, 9, -18, 29, 115, -14, -9, -21, -51, -3, 32, 14, 9, -72, 39, -35, 26, 19, -14, -20, 32, 23, -29, -16, 19, 19, -44, -8, -48, 67, -43, -14, 19, 14, 11, -21, -16, 9, 31, -25
DATA -14, 25, -47, 26, 0, -7, -14, -9, 33, 38, -34, 50, 10, 2, -1, 8, -25, -17, -15, 45, 2, 0, -2, -15, 47, 19, -39, -7, -15, 0, 2, 40, 0, 31, 20, 5, -35, -13, 4, 26, 19, 9, 26, 5, 23, 100
DATA -60, 5, -77, -31, -5, 38, -18, 9, 29, 8, 42, 61, 14, -3, -128, -26, 9, 32, 20, 66, 54, 7, 42, 56, 22, 22, -84, 19, -97, 118, 45, -27, -55, 46, 129, 152, 60, -163, 16, 2, -5, -28, 15, -3
DATA 6, 13, -4, -11, -19, -32, 3, 12, -30, 63, -6, 58, 7, -40, 34, -11, 5, -27, -15, -26, 51, -2, 25, 59, -19, -55, 24, -3, -11, 8, -100, -38, 42, 4, 20, 36, 10, 25, -28, -15, -2, 41, -19
DATA 28, 0, 49, 3, 82, 50, -11, -3, 66, -12, -16, -43, -27, 2, 7, -9, -28, 29, 4, 23, -8, -2, 18, -37, -7, 17, -39, -11, -19, -37, 27, 22, -27, 27, 10, 18, 21, -57, 22, 44, -7, -16, -8, 45
DATA 18, -15, 6, -52, -49, -3, -31, 19, -24, -12, 1, -28, -6, -26, 11, 12, 12, 26, -5, 30, 6, 13, -28, -19, -3, 20, -11, -40, -21, 35, 24, 31, 30, 19, -21, 5, 23, -20, 4, -116, 1, 6, 22, -40
DATA 5, 35, 49, 17, -11, 19, -3, 3, 44, 78, 5, -86, 15, -3, -13, -25, 36, 40, 22, -286, -19, -10, -21, 8, 27, 22, 10, 1, 25, -7, -16, -79, 22, -30, 49, 4, -4, -18, 8, -10, 15, -44, 35, 80
DATA 35, -51, 69, 35, 71, -38, -67, 49, 89, -18, -106, -37, -38, 14, 11, -16, 36, 30, -59, 3, 56, -35, 1, -80, 36, 33, 2, -34, -9, -26, -12, -10, -16, -47, -30, -17, 0, 34, 23, 0, -16, -10
DATA -23, 28, -28, -59, 12, -65, 0, -11, -14, 13, -4, -1, -5, -55, -34, -24, 51, -34, 8, -7, -27, 24, 19, -4, 40, 23, -25, 18, 36, 61, -5, 16, -10, 36, -2, -18, 3, 16, -35, 5, 23, 173, -17
DATA -30, -6, 12, -10, 9, 14, -45, -5, 102, -70, -11, -24, 9, 20, 13, 39, -39, -15, 91, 59, 49, -57, 2, -19, 10, 6, -4, -47, 57, 4, -6, 49, -23, -2, 3, -20, 34, -107, -26, -20, -7, 0, -127
DATA -162, -14, 227, -16, 32, 16, -15, 2, 26, 21, -1, 26, 6, 53, -6, 32, 46, 17, 80, 19, 26, 6, -30, 109, 58, -19, -123, 58, 6, 9, 15, -19, -13, 14, 50, -32, -47, 24, -10, -31, -18, -8, -33
DATA 25, 4, 16, 6, 14, 12, -16, 1, 79, 38, -41, 27, -23, -11, -22, 4, -29, -89, 33, -21, 24, 53, -35, -1, -64, 61, 12, -108, 1, -11, -10, -37, 42, 11, -8, 38, 2, 15, -55, 15, 18, -160, 54
DATA -36, 79, 18, -38, -57, 78, 20, -3, -60, -14, 0, -27, 0, -253, -20, 15, -21, -19, -26, -56, 19, 68, -338, -149, 71, -13, -47, -5, 23, 114, -18, 23, -14, -93, -5, 29, 46, -59, 8, 8, 69
DATA -24, 36, 16, -29, -4, 79, 25, 10, -97, -15, 17, 72, 8, -24, 4, -4, 95, 56, 6, -40, -128, 42, -82, 19, -1, -62, 26, 2, 9, 30, -96, 36, 13, 0, -43, 8, -74, 15, 24, -81, -2, 26, 25, 4, -16
DATA 12, -1, 38, 23, 48, -25, 7, 23, -21, 29, 12, -44, 25, 11, -41, -17, 30, -24, -11, 43, 18, -71, 41, -4, -3, 6, 50, -2, -36, -14, 22, 42, -72, 9, 12, -74, -12, -87, -14, 43, 18, -1, -25
DATA 10, 62, -27, -31, 2, 6, 47, -15, 35, -25, -3, -5, -12, 9, -32, 2, -4, 15, 129, -73, -60, -26, 57, -21, -207, -130, 56, 116, 0, 15, 35, 0, 22, 34, 14, -10, 59, 41, -51, 39, -49, -10, 126
DATA -65, -49, -18, 55, 59, -140, -167, 55, 90, -89, -1, -14, -16, 41, -3, 20, -47, 24, -7, 8, 17, 58, 30, 24, 29, -19, 16, -13, -21, 41, 1, -12, -50, 11, 9, -17, 62, 5, 60, 54, 18, -22, 43
DATA -75, -22, -37, -18, 40, 13, 24, -26, 18, -18, 31, 29, -47, -34, -55, -22, -7, -25, -3, 22, -23, -15, 58, -69, -32, 21, 6, 3, 16, 4, 44, 8, -20, -9, -48, -24, 13, 30, 28, 32, 45, -6, -10
DATA 8, -22, 37, -53, -60, 49, -53, -144, -88, -20, 32, 87, -1, -40, -26, 56, 15, 34, -45, -6, -17, -5, 6, -3, 23, 11, -14, 21, 6, 1, 33, -11, 0, 70, -95, -31, 19, 65, 43, -132, -136, -9, 23
DATA -93, 40, -16, -1, 51, -1, 11, 0, 12, 45, -28, 2, 131, 19, -2, 18, -9, 7, -22, -2, 31, 35, 1, -42, 55, 34, -34, -45, -54, -8, -43, -17, 8, -51, 26, -36, 56, 36, -43, 12, 38, 39, 13, -113
DATA -41, -40, -35, 44, -16, -5, -6, 25, -36, 74, 49, 4, 8, 45, -3, 3, 22, -21, 15, 0, -33, 14, 27, -7, 21, 39, 10, 37, 183, -4, 10, -26, 55, -19, -93, 68, -32, -225, 213, -76, 64, -16, -57
DATA -73, 79, 20, -44, 22, 14, 21, 52, -5, -29, 41, -11, 26, 4, 20, 4, 11, -11, -63, 17, -12, 109, 36, -18, 2, 57, -2, -74, -35, -12, -21, -44, 13, 70, 16, 9, 29, -29, 17, -55, 11, -59, -159
DATA 76, -42, 46, 11, -10, -66, 120, -9, -27, -61, -16, 1, -23, 79, -21, -22, 29, 59, 22, 32, 27, -4, 27, -10, -20, 24, -93, -10, 9, -12, -12, -2, 3, -2, -94, -69, -3, 11, -52, 43, 22, 21
DATA 32, -16, 15, -21, 16, -31, 7, -4, 38, 30, -5, 23, 11, -14, -12, -7, -35, -5, -21, 7, -21, 4, -53, -28, -83, -19, 14, 145, -50, -29, 54, -111, -12, 95, -337, 251, 244, 116, -77, -120
DATA 209, 184, -147, -190, 21, 29, -6, -39, -46, -2, 12, -27, 7, -40, 61, -65, 65, 7, -61, 47, 41, 20, 15, -19, 91, 89, 43, -95, -52, -12, 1, 11, 33, -12, -1, 12, 17, 9, 18, 39, -28, -15
DATA -90, -61, -46, -78, 8, 63, -93, -46, 57, 54, 27, 11, -4, 26, 13, -2, -26, -8, -34, 9, 79, -14, 60, 11, -39, -9, 56, -6, -42, -29, 21, 15, 41, 9
DATA 2334, 5829, 5236, 4834, 2187, 6347, 5290, 5519, 4125, 3453, 2922, 2483, 2717, 4957, 2453, 5273, 7072, 6500, 4485, 1428, 7609, 5783, -274, 4295
DATA -6, 54, -64, -12, 8, -63, 4, -1, -10, 65, 42, -22, -34, -5, 7, 3, -11, -40, 50, 18, -16, -11, 32, 49, -6, 1, -41, 14, -2, -1, -43, -83, 4, -26, 59, -27, -6, 10, -43, 73, 12, 54, -34
DATA -25, 5, -12, 77, 28, 79, -77, -1, -4, -1, -71, 4, 15, 13, 7, 21, 128, 15, 47, -436, -271, -14, 6, 5, -84, 1, -17, -40, -78, 3, 48, 26, -4, -14, 44, 55, 74, 44, 36, -450, -556, -11, 16
DATA -165, -288, 6, -4, 58, 123, 42, 18, -40, 48
DATA -1336, 351, 599, -1995