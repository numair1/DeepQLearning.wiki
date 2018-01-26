This code contains all the files used to train an agent in the simulation defined in Prof. Ashkan's paper. The same methodology defined in the 2014 Atari Deep reinforcement Learning paper is utilized. The following files are contained in this folder.
* simulation.py - Contains the simulation defined. Has the following methods.
    * def get_first_state(self): Returns tuple of [NAT, D, A1c, BP, Weight],C_t at beginning of trajectory. The initialization of the A1c level can be played around with by changing the A1c_0 line. 
    * get_next_state(self,prev_state,action): Based on the previous state and action, the next state is return. This methods utilizes the following helper methods. Each of these is detailed later below. 
        * get_bp_t
        * get_w_t
        * get_c_t
        * get_d_t
        * get_A1c

        **Important:** Since when NAT is 4, augment is not an option, this method produced the exact same output for action 1 or 0 when NAT==4.
    * def get_custom_first_state(self,starting_NAT, starting_D,starting_A1c_cat): Return tuple based on custom specifications of NAT,D,cat.A1c. Used for the purpose of evaluating the DQN. 
    * def is_next_action_deterministic(self,state): Returns a boolean value specifying if the next action is a deterministic action or needs to be decided by the network. Based on simulation model defined in paper.
    * def get_next_deterministic_action(self,state): Returns 1 or 0 based on what the next deterministic action needs to be. 
    * def get_bp_t(self,prev_bp,eps): Returns bp_t based on prev_bp.
    * def get_w_t(self,prev_w,eps): Returns bp_t based on prev_w.
    * def get_c_t(self,prev_A1c,prev_NAT): Returns 1 or 0 for the death indicator at time t.
    * def get_d_t(self,action,prev_NAT): Returns 1 or 0 indicating discontinuation of treatment at time t.
    * def get_A1c(self,prev_state,action,d_t,eps): Returns A1c level at time t.
    * get_reward(self,new_state,C_t,action): Returns reward. Can be modified to work with custom rewards. 
* Qnetwork.py - Defines the Qnetwork along with the loss and the type of optimizer to use along with the its hyper parameters.
    * Network - Choice of two or three layer neural net typically going with first layer of size (5,4) and second layer of size (4,2). Choice of rectified linear activation unit.
    * Loss - Initially simple least squares minimization error was utilized. However, based on implementations, the following loss formulation was utilized.

     `self.y=tf.placeholder(shape=[None],dtype=tf.float32)
      self.online_q_values=self.Qout3
      self.actions_array=tf.placeholder(shape=[None],dtype=tf.int32)
      q_value=tf.reduce_sum(self.online_q_values*tf.one_hot(self.actions_array,2),axis=1,keep_dims=True)
      error=tf.abs(self.y-q_value)
      clipped_error = tf.clip_by_value(error, 0.0, 1.0)
      linear_error = 2 * (error - clipped_error)
      self.loss = tf.reduce_mean(tf.square(clipped_error) + linear_error)`
  	

    * Optimizer - Momentum optimizer with learning rate 0.001 and momentum 0.95 used. 

* erbuffer.py - Implements the same Experience Buffer implemented in Eric_NeuralNet.

* Experience_Replay_QNet.py - Implements the DQN training procedure. Evaluates ever 50 steps. The epoch that earns maximum reward summed over all the evaluation states is preserved and saved as the best model. Implements the same algorithm specified in the Atari DQN paper. To train the network run the script and it will automatically save all the relevant models. The hyper parameters can be changed by changing the relevant variables in the code.

* evaluate_net.py & evaluate_trajectory.py - Both built to evaluate the trained model. Evaluate net evaluates each state for 500 iterations and takes the mean. Whereas evaluate_trajectory is meant to visualize one trajectory at a time and examine the decisions made by the network.

* Performance - This network fails to perform effectively. The loss and the rewards from each state over time can be visualized below.

![Reward From 0,0,2](https://github.com/numair1/DeepQLearning/blob/master/GGQ/graphs/0%2C0%2C2.png)