import numpy as np
import copy
rfile = open("input.txt","r")
inputs = rfile.readlines()
objective = inputs[1]
i = 4
A = []
b = []
c = []
constraint_types = []
while inputs[i] != "\n":
    row = inputs[i]
    A.append([int(x) for x in row.split(", ")])
    i+=1
i += 2
while inputs[i] != "\n":
    b.append(int(inputs[i]))
    i += 1
i += 2
while inputs[i] != "\n":
    constraint_types.append(inputs[i].rstrip())
    i += 1
i += 2
c = [int(x) for x in inputs[i].split(", ")]

NUM_VAR= len(A[0])

def to_standard(A,constraint_types):
    for m in range(len(A)):
        if constraint_types[m] == "<=":
            c.append(0)
            for i in range(len(A)):
                if (i == m):
                    A[i].append(1)
                else:
                    A[i].append(0)
        elif constraint_types[m] == ">=":
            c.append(0)
            for i in range(len(A)):
                if ( i == m):
                    A[i].append(-1)
                else:
                    A[i].append(0)
        else:
            continue

def simplex_help(A,b,c,basic_x,bfs):
    unbdd= False
    cb = []
    for e in basic_x:
        cb.append(c[e])
    chat= [0]*len(c)
    for j in range(len(c)):
        chat[j]= c[j] - np.array(cb, dtype= np.float64).__matmul__(A[:, j])
    chat= np.array(chat, dtype= np.float64)
    while True:
        if round(np.min(chat), 10)>=0:
            break
        else:
            pivot_col=-1
            for i in range(len(chat)):
                if chat[i]<0:
                    pivot_col= i
                    break
            pivot_row=-1
            init_ratio= np.inf
            for i in range(len(A)):
                if(round(A[i, pivot_col], 10)>0 and round(b[i]/A[i, pivot_col], 10)<init_ratio):
                    pivot_row= i
                    init_ratio= round(b[i]/A[i, pivot_col], 10)
            if pivot_row==-1:
                unbdd= True
                break

            b[pivot_row]= round(b[pivot_row]/A[pivot_row, pivot_col], 10)           
            A[pivot_row, :]= np.round(A[pivot_row, :]/A[pivot_row, pivot_col], 10)
            for i in range(len(A)):
                if i!=pivot_row:
                    b[i]= round(b[i]- A[i, pivot_col]*b[pivot_row], 10)
                    A[i, :]= np.round(A[i, :]- A[i, pivot_col]*A[pivot_row, :], 10)
            chat= np.round(chat - chat[pivot_col]*A[pivot_row, :], 10)
            basic_x[pivot_row]= pivot_col
            bfs= [0]*len(bfs)
            for i in range(len(basic_x)):
                bfs[basic_x[i]]= b[i]
    return A, b, chat, basic_x, bfs, unbdd




def simplex_algo(A,b,c,constraint_types,objective):
    to_standard(A,constraint_types)
    infeas= False
    n= len(A[0])
    m= len(A)
    ans = {}
    if objective == "maximize\n":
        for i in range(len(c)):
            c[i]= -1*c[i]

    aux_c = [0]*(len(A[0])) + [1]*len(A)
    for l in range(len(b)):
        if(b[l] < 0):
            b[l] *= -1
            A[l].map(lambda x: -1*x)
    
    for k in range(len(constraint_types)):
        for i in range(len(A)):
                if ( i == k):
                    A[i].append(1)
                else:
                    A[i].append(0)
    basic_x = []
    bfs = [0]*(len(A[0]))
    for ind in range(n, n+m):
        basic_x.append(ind)
        bfs.append(b[ind-n])
    
    A= np.array(A, dtype= np.float64)
    b= np.array(b, dtype= np.float64)
    c= np.array(c, dtype= np.float64)
    A,b,aux_chat,basic_x,bfs,unbdd=simplex_help(A,b,aux_c,basic_x,bfs)

    cost_aux=0
    for i in range(n, n+m):
        cost_aux+= bfs[i]
    if cost_aux!=0:
        infeas= True
        return
    else:
        temp=[]
        for i in range(len(basic_x)):
            if basic_x[i]<n:
                temp.append(basic_x[i])
            else:
                pivot_row=i
                pivot_col=-1
                for j in range(n):
                    if(round(A[pivot_row,j],10)!=0):
                        pivot_col=j
                        break    
                if(pivot_col!=-1): 
                    b[pivot_row]= round(b[pivot_row]/A[pivot_row, pivot_col], 10)           
                    A[pivot_row, :]= np.round(A[pivot_row, :]/A[pivot_row, pivot_col], 10)
                    for i in range(len(A)):
                        if i!=pivot_row:
                            b[i]= round(b[i]- A[i, pivot_col]*b[pivot_row], 10)
                            A[i, :]= np.round(A[i, :]- A[i, pivot_col]*A[pivot_row, :], 10)
                    basic_x[pivot_row]= pivot_col
                    bfs= [0]*len(bfs)
                    for i in range(len(basic_x)):
                        bfs[basic_x[i]]= b[i]
                else:
                    newA= np.zeros((A.shape[0]-1, A.shape[1]))
                    newb= np.zeros(b.shape[0]-1)
                    for k in range(len(A)):
                        if k<i:
                            newA[k]=A[k]
                            newb[k]= b[k]
                        elif k>i:
                            newA[k-1]= A[k]
                            newb[k-1]= b[k]
                    A= newA
                    b= newb

        basic_x=np.array(temp)
        bfs= [0]*len(bfs)
        for i in range(len(basic_x)):
            bfs[basic_x[i]]= b[i]
        A= A[:, 0:n]
        bfs= bfs[0:n]

        A,b,chat,basic_x,bfs,unbdd=simplex_help(A,b,c,basic_x,bfs)
        return A, b, chat, basic_x, bfs, unbdd, infeas,c


def dual_simplex(AB_invA, xb, chat, basic_x):
    feasible= True
    while(np.min(xb)<0 and feasible==True): # When there is a negative value in the solution xb
        pivot_row=-1
        for i in range(len(xb)):
            if xb[i]<0:
                pivot_row=i
                break
        min_val= np.inf
        pivot_col=-1
        for j in range(AB_invA.shape[1]):
            if AB_invA[pivot_row, j]<0:
                if np.round(chat[j]/abs(AB_invA[pivot_row, j]),10)<np.round(min_val,10):
                    min_val= chat[j]/abs(AB_invA[pivot_row, j])
                    pivot_col= j
        if pivot_col==-1:
            feasible= False
        else:
            pivot_elem= AB_invA[pivot_row, pivot_col]
            xb[pivot_row]= round(xb[pivot_row]/pivot_elem,10)
            AB_invA[pivot_row, :]= np.round(AB_invA[pivot_row, :]/pivot_elem,10)
            chat= chat- AB_invA[pivot_row, :]*chat[pivot_col]
            for i in range(AB_invA.shape[0]):
                np.round(AB_invA,decimals=10,out=None)
                if i!=pivot_row:
                    xb[i]= round(xb[i] - round(xb[pivot_row]*AB_invA[i, pivot_col], 10), 10)
                    AB_invA[i, :]= np.round(AB_invA[i, :] - AB_invA[pivot_row, :]*(round(AB_invA[i, pivot_col],10)),10)   
            basic_x[pivot_row]= pivot_col

    if feasible==False:
        return None,None,None,None,False
    else:
        return AB_invA,xb,chat,basic_x,True

def gomory(A,b,c, objective):
    A, b, c, basic_x, bfs, unbdd, infeas,ch = simplex_algo(A,b,c,constraint_types,objective)
    if(not unbdd and not infeas):
        basic_x= basic_x.tolist()
        bfs=np.round(bfs, 10)
        print("initial_solution: ",', '.join(map(str,bfs[0:NUM_VAR])))
        n = len(bfs)
        frac=b - np.floor(b)
        for j in range(len(b)):
            if abs(frac[j]-1) <= 1e-4:
                frac[j] = 0
        num_cuts = 0
        while(np.max(frac)>=1e-5):
            num_cuts += 1
            m=A.shape[0]
            index = np.argmax(frac)
            r= A[index,:]
            r = np.floor(r)-r
            A =  np.vstack((A,r))
            col = [0 for _ in range(m+1)]
            col[m]=1
            col=np.matrix(col)
            A= np.hstack((A,np.transpose(col)))
            b = np.append(b,-frac[index])
            basic_x.append(A.shape[1])
            c= np.append(c,0)
            threshold = 1e-5
            A = np.where(np.abs(A) < threshold, 0, A)
            b= np.where(np.abs(b) < threshold,0, b)
            c= np.where(np.abs(c) < threshold,0, c)
            A,b,c,basic_x,flag= dual_simplex(A,b,c,basic_x)
            if not flag:
                print("final_solution:")
                print("solution_status: infeasible")
                print("number_of_cuts: ",num_cuts)
                print("optimal_value:")
                return
            frac=b - np.floor(b)
            for j in range(len(b)):
                if abs(frac[j]-1) <= 1e-4:
                    frac[j] = 0

        x = [0]*n
        for i in range(len(basic_x)):
            if(basic_x[i] < n):
                x[basic_x[i]] = b[i]
        x= np.round(x, 5)
        cost = 0
        for z in range(len(ch)):
            cost += np.round(ch[z]*x[z], 5)
        print("final_solution: ",', '.join(map(str,x[0:NUM_VAR])))
        print("solution_status: ","optimal")
        print("number_of_cuts: ",num_cuts)
        if objective== "maximize\n":
            cost= -1*cost
        print("optimal_value: ", cost)
    elif(unbdd):
        print("initial_solution:")
        print("final_solution:")
        print("solution_status: ", "unbounded")
        print("number_of_cuts: 0")
        print("optimal_value:")
        return
    else:
        print("initial_solution:")
        print("final_solution:")
        print("solution_status: ", "infeasible")
        print("number_of_cuts: 0")
        print("optimal_value:")
        return

gomory(A,b,c, objective)
