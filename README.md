

The Script need to be run in the following order:

track_data.py : Tracks objects in the video and saves their coordinates.
trim_data.py : Trims the video data to the relevant segments based on timestamps.
calculate_angles.py : Calculates angles between tracked points and saves the results.
calculate_angular_kinematics.py : Computes angular kinematics from the calculated angles.
regression.py: Performs regression analysis on the angular kinematics data.
visualize_predictions.py : Visualizes the predictions from the regression analysis. (at certain timestamps)