import numpy as np
from numpy import random as rd

import math

import qit
import qit.gate as gate
import qit.state as state

import pandas as pd
import matplotlib.pyplot as plt

import scipy.stats
#Input: Integer to specify the length of the message (default value = 10)
#Ouput: A list with random binary value of length n.
def RandomMessage(n=10):
    return rd.randint(2, size=(n))

#Input: 
#       s: Integer to specify the length of the message
#       r: Integer to specify the length of the dummy qubits
#Output: A list with random location of 1's and 0's where the total number of 1's is s, and the total number of 0's is r 
def GenerateMeasureReflectList(s,r):
    randomList = ([0]*r + [1]*s)
    rd.shuffle(randomList)
    return randomList
#Input:
#       n: Integer to specify the length of the return list
#       p: The probability for 1 to be chosen for each index
#Output: A list with random 0's and 1's where 1's each index of the list has the probability of 
def RandomMeasureReflectList(n,p):
    choosingList = [0,1]
    probList = [1-p,p]
    randomList = rd.choice(choosingList, n, p=probList)
    return randomList

#Input:
#       listA: the list at the origin
#       listB: the list at the destination
#       eveProbability: the probability of Eve measures and replays a sending qubit
#Output: 2 input lists, a boolean value indicate whether Eve has attacked, a list indicate the indicies of Eve attacked
def QubitPropagateEKPSQPC(listA, listB, eveProbability=1.00):
    listB = listA
    listA = []
    (eveMeasure,listB,eveMeasureList) = EveMA(listB,eveProbability)
    return (listA,listB,eveMeasure,eveMeasureList)

#Input:
#       listA: the list at the origin
#       listB: the list at the destination
#       wProbability: the probability of a qubit is disturbed
#Output: 2 input lists, a list of indices which qubit is disturbed
def QubitDisturbedEstimate(listA, listB, wProbability):
    #From A to B
    listB = listA
    listA = []
    (_,listB,wDisturbedList) = EveMA(listB,wProbability)
    #From B to A where B reflected all the qubit
    listA = listB
    listB = []
    return (listA,listB,wDisturbedList)

#Input:
#       listA: the list at the origin
#       listB: the list at the destination
#       wProbability: the probability of a qubit is disturbed
#       eveProbability: the probability of Eve measures and replays a sending qubit
#Output: 2 input lists, a list indicate the indicies of Eve attacked, a list of indices which qubit is disturbed, a list indicate the indicies of Eve attacked
def QubitPropagateREKPSQPC(listA, listB, wProbability, eveProbability):
    listB = listA
    listA = []
    (_,listB,wDisturbedList) = EveMA(listB,wProbability)
    (eveMeasure,listB,eveMeasureList) = EveMA(listB,eveProbability)
    return (listA,listB,wDisturbedList,eveMeasure,eveMeasureList)

#Input: 
#       a: basic 2-qubit state
#Output: Bell state which from the input
def MyBellEPRPair(a):
    CNOT = gate.mod_add(2,2)
    H = gate.qft(2)
    I = gate.id(2)
    U = CNOT @ qit.tensor(H,I)
    return state.State.u_propagate(a,U)

#Input: 
#       a: 2-qubit state
#Output: an array of size 2 where index 0 is the measured left qubit, index 1 is the measured right qubit
def MeasurementMacro(a):
    (_, b, a)= a.measure((0, 1), do='C')
    return np.array(np.unravel_index(b, (2, 2)))

#Input: 
#       b: a classical bit (1/0 exclusively) represent as an Integer
#Output: Flipped classical bit 
#Function for flipping the bit
def FlipBit(b):
    if b:
        return 0
    return 1

#Input: 
#       a: 2-qubit state
#Output: an array of size 2 where index 0 is the measured left qubit, index 1 is the measured right qubit
def BellMeasurement(a):
    CNOT = gate.mod_add(2,2)
    H = gate.qft(2)
    I = gate.id(2)
    U = qit.tensor(H,I) @ CNOT
    r = state.State.u_propagate(a,U)
    return MeasurementMacro(r)

#Input:
#       m1: measured 1st qubit from the 2-qubit state 
#       m2: measured 2nd qubit from the 2-qubit state
#       i: Bell state chosen by Alice represent as an Integer where i = 0 is |phi+>, i = 1 is |psi->
#Output: a classical bit (1/0 exclusively) represent as an Integer
def TeleFetch(m1,m2,i):
    #convert m1 and m2 to bit-string 
    bitString = str(m1)+str(m2)
    if (bitString == "00" or bitString == "10"): #this implies Alice qubit is 0
        if i: #Phi- is used as Bell state
            return 1
        else: #Psi+ is used as Bell state
            return 0
    else: #this implies Alice qubit is 1
        if i: #Phi- is used as Bell state
            return 0
        else: #Psi+ is used as Bell state
            return 1
#Input:
#       m1: measured 1st qubit from the 2-qubit state 
#       m2: measured 2nd qubit from the 2-qubit state
#       i: Bell state chosen by Alice represent as an Integer where i = 0 is |phi+>, i = 1 is |psi->
#Output: Boolean value indicate whether an adversary between the connection
#Check for advesary, where m1 == m2 == i notifies there is no adversary. Otherwise, there is a presence of an adversary
def AliceExamines(m1,m2,i):
    if (m1 == m2 == i):
        return False
    return True

#Input:
#       psi: a 2-qubit state
#Output: a pair of 2 measured qubits
#What a person does when measure, we need to measure Alice qubit because it is crucial for this simulation to pair with the prepaired |0> of Bob,
#or Eve when measure since it is impossible to physically distance 2 qubits in our simulation
def Measure(psi):
    mArr = MeasurementMacro(psi)
    return (mArr[1],mArr[0])

#Input:
#       psi: a 2-qubit state
#Output: 2-qubit state
#Simulate the reflection/replay
def Reflect(psi):
    return psi

#Input:
#       aliceBit: a classical bit from the qubit that Alice holds
#       bobBit: a classical bit from the qubit that Bob holds (default=0)
#Output: 2-qubit basic state
#This function simulates when Bob send |0> back, and Eve's attack.
def GenerateBasicQubitPair(aliceBit,bobBit=0):
    if bobBit:
        if aliceBit:
            return qit.State('11')
        return qit.State('01')
    else:
        if aliceBit:
            return qit.State('10')
        return qit.State('00')

#Input:
#       aliceQubit: the 2-qubit basis state from the qubit that Alice holds and the prepaired |0>
#       i: Bell state chosen by Alice represent as an Integer where i = 0 is |phi+>, i = 1 is |psi->
#Output: a classical bit (1/0 exclusively) represent as an Integer (see TeleFetch function for more detail)
def OBP(aliceQubit,i):
    mArr = BellMeasurement(aliceQubit)
    return TeleFetch(mArr[0],mArr[1],i)

#Input:
#       qubitList: a list of qubits for Eve to do the attack
#       probability: probability of Eve does the attack on 1 qubit
#Output:
#       eveAttack: a boolean value that indicate whether Eve has attacked
#       qubitList:  return a list after Eve has attacked
def EveMA(qubitList,probability):
    eveMeasureList = RandomMeasureReflectList(len(qubitList),probability) #A list of the indicies that Eve will measure and replay or not

    if (1 in eveMeasureList):
        eveAttack = True
    else:
        eveAttack = False

    for i in range(len(eveMeasureList)):
        if (eveMeasureList[i]):
            (bobBit,aliceBit) = Measure(qubitList[i])
            qubitList[i] = GenerateBasicQubitPair(aliceBit,bobBit)
        else:
            qubitList[i] = Reflect(qubitList[i])
    return (eveAttack,qubitList,eveMeasureList)
            


#Input: 
#       m: the message that Alice want to send, represent as an array of Integers where the value is 1 or 0.
#       numDumBit: number of dummy qubits that Alice want to use
#       eP: the probability of Eve measures and replays a sending qubit
#Output: 
#       eveMeasured: a boolean value that indicate whether Eve has attacked
#       aliceCheckAd: a boolean value that indicate whether Alice is successfully detected Eve
#       bobMeasuredBits: The message at Bob' site after the protocol is completed
#       eveMeasuredList: The list contains elements indicate Eve's measure or reflect
#The control flow of the simulation
def EKPSQPC(m,numDumBit,eP):
    #Alice generate random message and dummy qubits
    aliceChoice = RandomMessage(len(m)+numDumBit)
    aliceQubitList = []
    #This use to notify Bob either FLIP or KEEP
    aliceNotifBob = []
    aliceCheckAd = False

    bobQubitList = []
    bobMeasuredBits = []

    #Alice choose a Bell state based on the randomly choosing number
    for x in aliceChoice:
        if x:
            aliceQubitList.append(MyBellEPRPair(qit.State('11')))
        else:
            aliceQubitList.append(MyBellEPRPair(qit.State('00')))
    
    #Point-to-point propagation
    (aliceQubitList,bobQubitList,eveMeasured,eveMeasuredList) = QubitPropagateEKPSQPC(aliceQubitList,bobQubitList,eP)

    #Bob randomly chooses either to measure or not, this will be changed when we use the message of length s+r where Bob choose s qubits to measure 
    #and reflect r qubits back to Alice
    #Noted that this is a classical bit list, thus we can duplicate its content
    bobACKList = GenerateMeasureReflectList(len(m),numDumBit)

    #Bob chooses b/w Measuring vs Reflecting
    for i in range(len(bobACKList)):
        bobChoice = bobACKList[i]
        if bobChoice:
            (bobBit,aliceBit) = Measure(bobQubitList[i])
            bobMeasuredBits.append(bobBit)
            bobQubitList[i] = GenerateBasicQubitPair(aliceBit)
        else:
            bobQubitList[i] = Reflect(bobQubitList[i])

    #Point-to-point propagation
    (bobQubitList,aliceQubitList,_,_) = QubitPropagateEKPSQPC(bobQubitList,aliceQubitList,0)
    aliceACKList = bobACKList

    currMessageIndex = 0
    for i in range(len(aliceACKList)):
        aliceACK = aliceACKList[i]
        if aliceACK:
            guessBobBit = OBP(aliceQubitList[i],aliceChoice[i])
            #Flip bit
            if (guessBobBit != m[currMessageIndex]):
                #Sending the FLIP signal to Bob
                aliceNotifBob.append(1)
            else:
                #Sending the KEEP signal to Bob
                aliceNotifBob.append(0)
            currMessageIndex = currMessageIndex+1
        else:
            #Alice does the measurement when Bob reflects
            aliceMeasure = BellMeasurement(aliceQubitList[i])
            if (AliceExamines(aliceMeasure[0],aliceMeasure[1],aliceChoice[i])):
                #print("Adversary detected! (Index: " + str(i) +")")
                aliceCheckAd = not(aliceCheckAd)
                return (eveMeasured,aliceCheckAd,bobMeasuredBits,eveMeasuredList) #No flip bits when an adversary is detected (i.e., terminate the connection)
    
    #Flip bits at Bob
    for i in range(len(aliceNotifBob)):
        if aliceNotifBob[i]:
            bobMeasuredBits[i] = FlipBit(bobMeasuredBits[i])
    
    return (eveMeasured,aliceCheckAd,bobMeasuredBits,eveMeasuredList) 

#Input: 
#       m: the message that Alice want to send, represent as an array of Integers where the value is 1 or 0.
#       numDumBit: number of dummy qubits that Alice want to use
#       eP: the probability of Eve measures and replays a sending qubit
#       wP: the probability of a qubit is disturbed by other element like environment and hardware fault
#       wGiven: indicate whether the probability of a qubit is disturbed is given for the protocol (default = False)
#Output: 
#       eveMeasured: a boolean value that indicate whether Eve has attacked
#       aliceCheckAd: a boolean value that indicate whether Alice is successfully detected Eve
#       bobMeasuredBits: The message at Bob' site after the protocol is completed
#       eveMeasuredList: The list contains elements indicate Eve's measure or reflect
#The control flow of the simulation
def REKSQPC(m,numDumBit,eP,wP,wGiven=False,significantLevel=0.05):
    #Variables for statitical test
    wEstimate = 0
    kEstimate = 0
    z = 0
    pValue = 0
    numPMw = 0

    #Alice generate random message and dummy qubits
    aliceChoice = RandomMessage(len(m)+numDumBit)
    aliceEstimate = RandomMessage(len(m))
    aliceQubitList = []
    #This use to notify Bob either FLIP or KEEP
    aliceNotifBob = []
    aliceCheckAd = 0

    bobQubitList = []
    bobMeasuredBits = []

    if(wGiven):
        wEstimate = wP
    else:
        #Alice choose a Bell state based on the randomly choosing number
        for x in aliceEstimate:
            if x:
                aliceQubitList.append(MyBellEPRPair(qit.State('11')))
            else:
                aliceQubitList.append(MyBellEPRPair(qit.State('00')))
        #Simulate Alice sends s probing/dummy qubits to Bob and Bob reflects all of them back
        (aliceQubitList,bobQubitList,wDisturbedList) = QubitDisturbedEstimate(aliceQubitList,bobQubitList,wP)
        #Check for total number of Positive MRAD
        for i in range(len(m)):
            aliceMeasure = BellMeasurement(aliceQubitList[i])
            if (AliceExamines(aliceMeasure[0],aliceMeasure[1],aliceEstimate[i])):
                numPMw = numPMw + 1
        #Calculate the estimation for the probability that a qubit is disturbed
        wEstimate = (2*numPMw)/len(m)
    
    aliceQubitList = []
    #Alice choose a Bell state based on the randomly choosing number
    for x in aliceChoice:
        if x:
            aliceQubitList.append(MyBellEPRPair(qit.State('11')))
        else:
            aliceQubitList.append(MyBellEPRPair(qit.State('00')))
    
    #Point-to-point propagation
    (aliceQubitList,bobQubitList,_,eveMeasured,eveMeasuredList) = QubitPropagateREKPSQPC(aliceQubitList,bobQubitList,wP,eP)

    #Bob randomly chooses either to measure or not, this will be changed when we use the message of length s+r where Bob choose s qubits to measure 
    #and reflect r qubits back to Alice
    #Noted that this is a classical bit list, thus we can duplicate its content
    bobACKList = GenerateMeasureReflectList(len(m),numDumBit)

    #Bob chooses b/w Measuring vs Reflecting
    for i in range(len(bobACKList)):
        bobChoice = bobACKList[i]
        if bobChoice:
            (bobBit,aliceBit) = Measure(bobQubitList[i])
            bobMeasuredBits.append(bobBit)
            bobQubitList[i] = GenerateBasicQubitPair(aliceBit)
        else:
            bobQubitList[i] = Reflect(bobQubitList[i])

    #Point-to-point propagation
    (bobQubitList,aliceQubitList,_,_,_) = QubitPropagateREKPSQPC(bobQubitList,aliceQubitList,wP,0)
    aliceACKList = bobACKList

    currMessageIndex = 0
    for i in range(len(aliceACKList)):
        aliceACK = aliceACKList[i]
        if aliceACK:
            guessBobBit = OBP(aliceQubitList[i],aliceChoice[i])
            #Flip bit
            if (guessBobBit != m[currMessageIndex]):
                #Sending the FLIP signal to Bob
                aliceNotifBob.append(1)
            else:
                #Sending the KEEP signal to Bob
                aliceNotifBob.append(0)
            currMessageIndex = currMessageIndex+1
        else:
            #Alice does the measurement when Bob reflects
            aliceMeasure = BellMeasurement(aliceQubitList[i])
            if (AliceExamines(aliceMeasure[0],aliceMeasure[1],aliceChoice[i])):
                aliceCheckAd = aliceCheckAd+1
    
    #Rate estimation
    #Calculate the estimation for the probability of a probing/dummy qubit is disturbed or attacked
    kEstimate = (2*aliceCheckAd)/numDumBit
    #Check if the probability of a qubit is disturbed is given
    if(wGiven):
        z = (kEstimate-wEstimate)/math.sqrt((2*kEstimate*(1-kEstimate/2))/numDumBit)
    else:
        vEstimate = (2*(numPMw+aliceCheckAd)/(len(m)+numDumBit))
        z = (kEstimate-wEstimate)/math.sqrt(2*vEstimate*(1-(1/2)*vEstimate)*((1/numDumBit)+(1/len(m))))
    #Calculate for the p-value based on Z (one-tailed)
    pValue = scipy.stats.norm.sf(abs(z))
    #Reject the Null Hypothesis (i.e., k = w) and accept Alternated Hypothesis (i.e., k > w) if p-value is less than or equal to the significant level
    if (pValue <= significantLevel):
        return (eveMeasured,True,bobMeasuredBits,eveMeasuredList)
    
    #Flip bits at Bob when we fail to reject the Null Hypothesis
    for i in range(len(aliceNotifBob)):
        if aliceNotifBob[i]:
            bobMeasuredBits[i] = FlipBit(bobMeasuredBits[i])
    
    return (eveMeasured,False,bobMeasuredBits,eveMeasuredList)

#plots
def modelData(results, testType):
    #set up X axis
    match testType:
        case "Probability Test":
            xAxis = [0,10,20,30,40,50,60,70,80,90]
        case "Message Length Test":
            xAxis = [5,10,15,20,25,30,35,40,45,50]
        case "Dummy Qubit Test":
            xAxis = [0,5,10,15,20,25,30,35,40,45]
        case "Dummy Qubit and Message Length Test":
            xAxis = [5,10,15,20,25,30,35,40,45,50]
        case "W Test":
            xAxis = [0,5,10,15,20,25,30,35,40,45]
        case "Significant Level Test":
            xAxis = [0,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45]
        case _:
            print("Test match error 2.")

    #set up bars
    outcomes = ['No Adversary Success', 'Failed to Detect Adversary', 'Wrong Termination with No Adversary', 'Successful Detection']
    #create dataframe
    df = pd.DataFrame(results, columns=outcomes, index = xAxis)
    #output
    #print(df)
    plot = df.plot(kind="bar", title=testType, figsize = (12,6))
    #set up Y label
    plt.ylabel("# Occurences")
    #set up X label (can't do this in the previous switch statement unfortunately)
    match testType:
        case "Probability Test":
            plt.xlabel("MRA Probability (%)")
        case "Message Length Test":
            plt.xlabel("Message Length")
        case "Dummy Qubit Test":
            plt.xlabel("# Dummy Qubits")
        case "Dummy Qubit and Message Length Test":
            plt.xlabel("Message Length and # Dummy Qubits")
        case "W Test":
            plt.xlabel("W Probability (%)")
        case "Significant Level Test":
            plt.xlabel("Significant Level")
        case _:
            print("Test match error 3.")
    plt.show();



def runTest(testType, numDummyQubit, messageLength, eveProbability):
    results = [];
    for i in range(0,10,1):
        results.append([0,0,0,0])
        print("Iteration #" + str(i) + "(Eve probability: " + str(eveProbability) + ")" + "(Alice Message Length: " + str(messageLength) + ")" + "(# Dummy Qubits: " + str(numDummyQubit) + ")" + ":")
        for j in range(0,50,1):
            aliceMessage = RandomMessage(messageLength)
            (eveMeasure,aliceCheckAd,bobMessage,eveMeasuredList) = EKPSQPC(aliceMessage,numDummyQubit,eveProbability)
            #print("Alice's Message:")
            #print(aliceMessage)
            #print("Bob's Message:")
            #print(bobMessage)
            #print("Eve's Measure List:")
            #print(eveMeasuredList)
            if (eveMeasure == False and aliceCheckAd == False):
                if (np.array_equal(aliceMessage,bobMessage)):
                    #print("Successfully transmitted (No adversary in the simulation)\n")
                    results[i][0] += 1
                else:
                    print("Failed (No adversary in the simulation)\n")
            elif (eveMeasure == True and aliceCheckAd == False):
                #print("Failed to detect adversary (Type A Error)\n")
                results[i][1] += 1
            elif (eveMeasure == False and aliceCheckAd == True):
                #print("Wrong termination while there is no adversary (Type B Error)\n")
                results[i][2] += 1
            else:
                #print("Successfully detected an adversary\n")
                results[i][3] += 1
        match testType:
            case "Probability Test":
                eveProbability+=0.10
            case "Message Length Test":
                messageLength+=5
            case "Dummy Qubit Test":
                numDummyQubit+=5
            case "Dummy Qubit and Message Length Test":
                numDummyQubit+=5
                messageLength+=5
            case _:
                print("Test match error 1.")
    modelData(results, testType)


#Testing 
def mainEKSQPC():
    runTest("Probability Test", 10, 20, 0)
    runTest("Message Length Test", 10, 5, 0.5)
    runTest("Dummy Qubit Test", 0, 20, 0.5)
    runTest("Dummy Qubit and Message Length Test", 5, 5, 0.5)



def REKSQPCTests(testType, numDummyQubit, eveProbability, wProbability, sigLevel):
    results = [];
    for i in range(0,10,1):
        results.append([0,0,0,0])
        print("Iteration #" + str(i) + "(Eve probability: " + str(eveProbability) + ")" + "(W Probability: " + str(wProbability) + ")" + "(Significant Level: " + str(sigLevel) + ")" +":")
        for j in range(0,10,1):
            aliceMessage = RandomMessage(100)
            (eveMeasure,aliceCheckAd,bobMessage,eveMeasuredList) = REKSQPC(aliceMessage,numDummyQubit,eveProbability,wProbability, True, sigLevel)
            '''
            print("Alice's Message:")
            print(aliceMessage)
            print("Bob's Message:")
            print(bobMessage)
            print("Eve's Measure List:")
            print(eveMeasuredList)
            '''
            if (eveMeasure == False and aliceCheckAd == False):
                if (np.array_equal(aliceMessage,bobMessage)):
                    #print("Successfully transmitted (No adversary in the simulation)\n")
                    results[i][0] += 1
                else:
                    print("Failed (No adversary in the simulation)\n")
            elif (eveMeasure == True and aliceCheckAd == False):
                #print("Failed to detect adversary (Type A Error)\n")
                results[i][1] += 1
            elif (eveMeasure == False and aliceCheckAd == True):
                #print("Wrong termination while there is no adversary (Type B Error)\n")
                results[i][2] += 1
            else:
                #print("Successfully detected an adversary\n")
                results[i][3] += 1
        match testType:
            case "Probability Test":
                eveProbability+=0.10
            case "W Test":
                wProbability+=0.05
            case "Significant Level Test":
                sigLevel+=0.05
            case _:
                print("Test match error 1.")
    modelData(results, testType)



def mainREKSQPC():
    REKSQPCTests("Probability Test", 100, 0.00, 0.05, 0.05)
    REKSQPCTests("W Test", 100, 0.25, 0.00, 0.05)
    REKSQPCTests("Significant Level Test", 100, 0.25, 0.05, 0.00)

mainEKSQPC()
mainREKSQPC()
