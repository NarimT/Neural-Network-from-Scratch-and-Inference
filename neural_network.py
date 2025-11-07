import numpy as np
import pandas as pd 
import scipy 
import matplotlib.pyplot as plt 
def sigmoid(x):
    return scipy.special.expit(x)
    
class NeuralNetwork:
    def __init__(self,inputnodes,hiddennodes,outputnodes,learningrate):
        self.inodes=inputnodes
        self.hnodes=hiddennodes
        self.onodes=outputnodes
        self.lr=learningrate

        # Intialize 3 on 3 random numpy array with range from -0.5 to 0.5 
        # self.iw=np.random.random((hiddennodes,inputnodes))-0.5
        # self.ow=np.random.random((outputnodes,hiddennodes))-0.5

        # More sophisticated approach to intialize random weight with normal distribution where 0 is center
        # and pow(hiddennodes,--0.5) is distance from the centr 
        self.iw=np.random.normal(0.0, pow(hiddennodes,-0.5),(hiddennodes,inputnodes))
        self.ow=np.random.normal(0.0,pow(outputnodes,-0.5),(outputnodes,hiddennodes))

        # Initialize activation function with scipy libray 
        self.activation_function = sigmoid

        pass

    def train(self,inputs_list,target_lists):
        inputs=np.array([inputs_list],ndmin=2).T
        targets=np.array([target_lists],ndmin=2).T

        #print(f'Inputs: \n{inputs.shape} {self.iw.shape}\n')
        #Layer_1
        hidden_input=self.iw@inputs
        hidden_output=self.activation_function(hidden_input)
        
        #Layer_2 
        final_input=self.ow@hidden_output
        final_output=self.activation_function(final_input)

        #Backpropagation 
        output_errors=targets-final_output
        
        #layer_2=output_erros*self.ow 
        hidden_errors=self.ow.T@output_errors
        #print(output_errors.shape,final_output.shape,hidden_output.shape)
        self.ow=self.ow+(self.lr*output_errors*final_output*(1-final_output))@hidden_output.T

        #layer_1=hiddern_erros*self.iw
        #print(input_errors.shape,hidden_errors.shape,hidden_output.shape)
        self.iw=self.iw+(self.lr*hidden_errors*hidden_output*(1-hidden_output))@inputs.T

        return output_errors
        
    def query(self,inputs_list):
        inputs=np.array(inputs_list,ndmin=2).T

        hidden_input=self.iw@inputs
        hidden_output=self.activation_function(hidden_input)

        final_input=self.ow@hidden_output
        final_output=self.activation_function(final_input) 
        
        return final_output
