# Catrapult Interfaces and Data Contracts

## 1. Conventions and Environment Rules
### 1.1 Grid Coordinate System
### 1.2 Entity Identifiers
### 1.3 Game Physics and Termination Conditions

## 2. Environment State Representation
### 2.1 PPO Observation Space
### 2.2 Discrete Action Space
### 2.3 Structured Text Serialization for SLM

## 3. Subgoal JSON Schema
### 3.1 Schema Fields and Types
### 3.2 Allowed Subgoal Types
### 3.3 Valid JSON Payload Examples
### 3.4 Validation Rules and Replanning Triggers

## 4. Trajectories, Replays, and Preference Datasets
### 4.1 Replay File Format
### 4.2 Trajectory Segment Schema
### 4.3 Preference Dataset Parquet Schema

## 5. Abstract Module Protocols
### 5.1 BasePlanner Protocol
### 5.2 BaseReward Protocol
### 5.3 SLMBackend Protocol