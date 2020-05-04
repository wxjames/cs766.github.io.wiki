# Hand signal recognition of workers on construction site by using deep learning networks based on video data
### Xin Wang, Department of Civil and Environmental Engineering, University of Wisconsin-Madison
## 1. Introduction
The construction industry involves complex and dynamic work environments that present new hazards to workers on a daily, or even hourly, basis (Neitzel et al., 2001). In construction industry, one of the main factors for a successful project is coordination in construction management (Neitzel et al., 2001; OPERC, 2019). Working in-sync with construction team on the ground is not only crucial for safety but can help to keep project running smoothly and on schedule. To help an operator follow instructions from his team, hand signal is a simple but effective method (NCCCO, 2010). On one hand, hand signal provides a standard mode for workers from different backgrounds and cultures to communicate with each other especially under the situation where the transportation of migrant workers has been fueled for centuries (Bust et al., 2008). On the other hand, since construction sites can be exceptionally loud and busy, hand signal aids operators to receive directions without the need for complicated equipments or even words, and guarantee the precision and accuracy needed for a job at the same time (Hagan et al., 2015).

As the communication between the operator and signalman, it is critical that the operator understands the given signals clearly because the safety of equipment operations depends in many situations on signals given to the operator (OSHA, 2010). Misunderstanding of hand signals may lead to injury accidents, delay even rework of construction. For example, a hoist engineer thought that a signal to lower the platform had been given and did what he thought. However, at the same time, a worker was driving a concrete buggy onto that platform, which did not exist anymore, causing the fall injuries of that worker (IONAPEX, 2013). It indicates that hand signals should be clearly recognized and understood in case of unnecessary construction injuries, delay even rework.

Various indicators suggest that conventional construction methodology has reached its limits (Bock, 2015). Robot-oriented automations enable the efficient deployment of advanced construction and building technology (Ardiny et al., 2015). The available technologies, such as onsite camera networks, computer vision algorithms, provide us effective methods to monitor and inspect onsite activities and construction re-sources (Zhang et al., 2018). Therefore, it is possible and of good importance for construction equipment to recognize hand signals on construction site automatically, thus increasing onsite safety and speeding up the automation of construction industry.

## 2. State-of-the-art for hand signal recognition
Currently, hand signal recognition has been widely adopted in various industry fields. For example, in the study of traffic hand signal training, Sermanet et al. (2011) and Puwatnuttasit et al. (2018) employed human gesture recognition to simulate traffic hand signal training for controlling the flow of the traffic. Also, in the field of sign language recognition, Ahmed et al. (2016) and Kumar et al. (2017) studied automatic sign language recognition system to make hearing impaired people have a better communication. As for human–computer interface improvement, various algorithms (Lu et al., 2016; De Smedt et al., 2016; Li et al., 2017) have been proposed to improve the accuracies of hand signal recognition. In addition, in the study of wearable device development, Shin and Sung (2016) Pan et al. (2018) adopted wearable sensors and gesture recognition algorithms to optimize the detect ability of wearable devices.

Many algorithms, including deep learning networks and statistical methods, have been proposed to improve the accuracy of hand signal recognition. Deep learning provides most of the state-of-the-art results for the tasks of hand gesture recognition. Zhu et al. (2018) combined three dimensional CNN and LSTM networks to recognize hand gestures. Attention mechanism was further embedded with the combined network to improve the overall recognition accuracy. Pan et al. (2018) designed a hybrid neural network named ORSNet for recognizing gestures based on IMU signals. The proposed ORSNet involved convolutional layers and recurrent layers to learn representative features and temporal correlations, respectively. For statistical methods, Singha and Das (2013) proposed an integrated system for recognizing hand gestures, which included three stages: separating skin colored regions from non-skin colored ones in preprocessing stage, calculating Eigen values for feature extraction and finally recognizing the gestures based on the Eigen values using the weighted Euclidean distance. Ahmed et al. (2016) presented an integrated statistical algorithm which consisted of three modules: real time detection of hand regions, hands trajectory tracking, and gesture recognition through the analysis of hand location variations.

Among all the methods, CNNs have been regarded as a powerful class of models for visual recognition problems (Shin and Sung, 2016; Kumar et al., 2017; Pan et al., 2018). Therefore, in this research, CNNs are going to be employed to recognize hand signals of workers on construction site based on video data.

## 3. Methodology
In this project, a hierarchical CNN architecture which was proposed by Köpüklü et al. (2019) was employed to achieve real-time detection and classification of hand signals. Fig. 1 illustrates the used workflow for an efficient real-time recognition system using a sliding window approach. In this architecture, two CNN models are included. One is the detector, which is a lightweight CNN to detect the existence of hand gestures, and the other is the classifier which utilizes a deep CNN to classify the detected gestures. Using the slide window approach, the detector and classifier models are fed by a sequence of frames with size n and m, respectively. Specifically, the workflow starts with a detector which is used as a switch to activate classifier if a gesture gets detected. In order to make use of previous predictions, the raw softmax probabilities of the previous detector predictions are added into a queue with size k, and a filtering on these raw values is applied. After those, the final detector decisions are obtained. When the detector switches the classifier on, weighted average probabilities for each class is calculated at each iteration. If the difference between two highest average probabilities is more than a threshold, then early detection is triggered; otherwise, we wait for the detector to switch off the classifier and the class with the highest score is predicted as late-detection. The description for the above real-time hand gesture recognition is brief. Please review the work of Köpüklü et al. (2019) for more details.

[[F1.PNG]]

The purpose of the detector is to distinguish between gesture and no gesture classes by running on a sequence of images. Its main and only role is to act as a switch for the classifier model. In this project, ResNet-10 architecture is constructed using the ResNet block as shown in Fig. 2. The feature sizes in each layer are small, which results in 862K parameters in total. BN, ReLU and group in Fig. 2 refers to batch normalization, rectified linear unit nonlinearities and the number of group convolutions, respectively.

[[F2.PNG]]

As for the classifier, ResNeXt-101 with the block unit in Fig. 2 is employed as the deep CNN architecture in this project. The specific details of ResNeXt-101 are shown in Table .1. N and F represent the number feature channels and the number of blocks, separately. It contains 49497K parameters totally. ResNeXt-101 was firstly proposed by He et al. (2016) for image recognition and further developed by Xie et al. (2017). Compared to other deep learning networks, ResNeXt is a simple, highly modularized network architecture for image classification. The network is constructed by repeating a building block that aggregates a set of transformations with the same topology. The simple design results in a homogeneous, multi-branch architecture that has only a few hyper-parameters to set. This strategy exposes a new dimension, which is called “cardinality” as an essential factor in addition to the dimensions of depth and width.

[[T1.PNG]]

## 4. Experiments
### 4.1 Dataset collection
To collect the dataset, ZED 2 stereo camera is selected as the recording camera due to its small size and integrating both RGB and depth modules. The two modality videos are recorded in the resolution of 672 × 376 with the frame rate of 15 fps. 

This project is intended for guiding tower cranes. In the real construction site, the camera is expected to be fixed at the control room of tower crane so that the computers can record and recognize hand signals of signalmen and guide the next movement of tower crane. According to American Society of Mechanical Engineers (2009), there are basically 10 classes of dynamic hand signals for signalmen to give commands. The above 10 classes of hand signals are summarized in Table 2. In this dataset, each hand signal is conducted for 100 times. The image samples for both RGB and depth modules are shown in Fig. 3.

[[T2.PNG]]

[[F3.PNG]]

### 4.2 Training for the detector and classifier
The dataset splits are created by distinct subjects with ratio 3:1:1 of training set, validation set and test set, respectively. Only training set and validation set are used in the training process for adjusting the parameters, while test set is employed to evaluate the trained model.

As for the parameter settings of the detector, ResNet-10 with input size of 8-frames is trained. The learning rate is 0.1 and batch size is 8. Finally, the test accuracy of the model achieves 98.8%.

To train the classifier, ResNeXt-101 with input size of 32-frames is selected. The model is pre-trained on Jester dataset to avoid under-fitting. I use stochastic gradient descent (SGD) with Nesterov momentum = 0.9, damping factor =0.9, and weight decay = 0.001 as optimizer. After pre-training on Jester dataset, the learning rate is started with 0.01, and divided by 10 at 10th and 25th epochs. The test accuracy achieves 98.0% eventually.
### 4.3 Real time detection and classification results
Table 3 shows real time classification results for sample video data. It can be seen that the predicted hand signal sequence is consistent with actual hand signal sequence. These five hand signals are detected at frame 107, 221, 322, 419, 510, separately, which are all late detections. The probabilities for each detected hand signals are 0.480, 0.553, 0.737, 0.564, 0.492, respectively. 

[[T3.PNG]]

Table 4 illustrates a part of the test set results. We can see that the predicted hand signal sequences are generally consistent with actual hand signal sequence. However, sometimes it will miss the detection of one hand signal for the input video sequence. To evaluate the overall accuracy of the test set, Levenshtein distance is used as the evaluation metric for classification results. The Levenshtein distance is a metric that measures distance between sequences by counting the number of item-level changes (insertion, deletion, or substitutions) to transform one sequence into the other. For example, let’s consider the following ground truth and predicted gestures of a video: 

Ground truth: [1, 3, 5, 7, 9, 2, 4, 6, 8]

Predicted: [1, 5, 7, 9, 2, 5, 6, 8]

For this example, the Levenshtein distance is 2: the hand signal of ”3” is not detected, and the hand signal of ”4” is substituted with ”5”. The average of this distance over the number of true target classes is defined as Levenshtein accuracy. Therefore, the accuracy is calculated as (9-2)/2=0.778.
Finally, the Levenshtein accuracy for each video is computed separately and the average Levenshtein accuracy achieves 0.908. 

[[T4.PNG]]

## 5. Conclusions
This paper presents the application of the novel two-model hierarchical architecture which was proposed by Köpüklü et al. (2019) for recognizing hand gestures in the construction field. A new dataset of hand signals for guiding tower cranes is created. The real-time recognition for hand signals of workers on construction site is conducted and the prediction results achieve satisfying performances.

As for the future work, I will continue to expand the hand signal dataset and improve the detection and classification architecture for better recognition accuracies.
## 6. References
* Ahmed, Washef, Kunal Chanda, and Soma Mitra. "Vision based hand gesture recognition using dynamic time warping for Indian sign language." 2016 International Conference on Information Science (ICIS). IEEE, 2016.
* Ardiny, H., Witwicki, S., & Mondada, F. (2015, October). Construction automation with autonomous mobile robots: A review. In 2015 3rd RSI International Conference on Robotics and Mechatronics (ICROM) (pp. 418-424). IEEE.
* ASME, 2009. Safety Standard for Cableways, Cranes, Derricks, Hoists, Hooks, Jacks, and Slings (B30.3-2009).
* Bock, T. (2015). The future of construction automation: Technological disruption and the upcoming ubiquity of robotics. Automation in Construction, 59, 113-121.
* Bust, P. D., Gibb, A. G., & Pink, S. (2008). Managing construction health and safety: Migrant workers and communicating safety messages. Safety science, 46(4), 585-602.
* De Smedt, Quentin, Hazem Wannous, and Jean-Philippe Vandeborre. "Skeleton-based dynamic hand gesture recognition." Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops. 2016.
* Hagan, P. E., Montgomery, J. F., & O'Reilly, J. T. (Eds.). (2015). Accident prevention manual for business & industry: engineering & technology. National Safety Council.
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770-778).
* IONAPEX, 2013. Safety Talk Report. http://www.ionapex.com/safety-talks/all-topics/mistaken-signals.shtml.
* Köpüklü, O., Gunduz, A., Kose, N., & Rigoll, G. (2019, May). Real-time hand gesture detection and classification using convolutional neural networks. In 2019 14th IEEE International Conference on Automatic Face & Gesture Recognition (FG 2019) (pp. 1-8). IEEE.
* Kumar, Pradeep, et al. "A multimodal framework for sensor based sign language recognition." Neurocomputing 259 (2017): 21-38.
* Li, Gang, et al. "Sparsity-driven micro-Doppler feature extraction for dynamic hand gesture recognition." IEEE Transactions on Aerospace and Electronic Systems 54.2 (2017): 655-665.
* Lu, Wei, Zheng Tong, and Jinghui Chu. "Dynamic hand gesture recognition with leap motion controller." IEEE Signal Processing Letters 23.9 (2016): 1188-1192.
* NCCCO, 2010. Signalperson Reference Manual.
* Neitzel, R. L., Seixas, N. S., & Ren, K. K. (2001). A review of crane safety in the construction industry. Applied occupational and environmental hygiene, 16(12), 1106-1117.
* OPERC, 2019. Hand signals for when excavations are used as cranes: A Voluntary code of practice. Birmingham City University.
* OSHA, 2010. Signal Person Requirements in OSHA’s New Crane Rule.
* Pan, Tse-Yu, et al. "Orsnet: A hybrid neural network for official sports referee signal recognition." Proceedings of the 1st International Workshop on Multimedia Content Analysis in Sports. 2018.
* Puwatnuttasit, Atid, and Worapan Kusakunniran. "Gesture Recognition for Traffic Hand-Signals Training Simulator Using Kinect." TENCON 2018-2018 IEEE Region 10 Conference. IEEE, 2018.
* Sermanet, Pierre, and Yann LeCun. "Traffic sign recognition with multi-scale convolutional networks." The 2011 International Joint Conference on Neural Networks. IEEE, 2011.
* Shin S, Sung W. Dynamic hand gesture recognition for wearable devices with low complexity recurrent neural networks.[J]. 2016.
* Singha, J., & Das, K. (2013). Recognition of Indian sign language in live video. arXiv preprint arXiv:1306.1301.
* Xie, S., Girshick, R., Dollár, P., Tu, Z., & He, K. (2017). Aggregated residual transformations for deep neural networks. In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 1492-1500).
* Zhang, B., Zhu, Z., Hammad, A., & Aly, W. (2018). Automatic matching of construction onsite resources under camera views. Automation in Construction, 91, 206-215.
* Zhu, G., Zhang, L., Mei, L., Shen, P., Shah, S. A. A., & Bennamoun, M. (2018). Attention in Convolutional LSTM for Gesture Recognition.