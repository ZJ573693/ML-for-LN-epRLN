# ML-for-LN-epRLN
# %%
#0.2描述统计之变量在各个数据集中的单因素
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, f_oneway

# 读取数据
data1 = pd.read_csv("/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.2.csv")


# 分类变量
categorical_variables = [
    'Age','Sex','BMI','Tumor border','Aspect ratio','Composition','Internal echo pattern','Internal echo homogeneous',
    'Calcification','Tumor internal vascularization','Tumor Peripheral blood flow','Location',
    'BRAF','Concurrent benign tumor','Mulifocality','Hashimoto','mETE','gETE','Tumor stage',
    'Dorsal involvement','Postoperative bleeding','Recurrent laryngeal nerve injury',
    'Hypoparathyroidism','Chyle leak',
    'Prelaryngeal LNM','Pretracheal LNM',
    'Paratracheal LNM','Con-Paratracheal LNM',
    'LNM-prRLN','TCLNM','LLNM',
]

# 数值变量
numeric_variables = ['age','bmi','Size',
    'Total cholesterol','Triglycerides','HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine',
    'TG','T3','T4','TSH','TRAB','TPO',
    'Intraoperative bleeding','Duration of surgery',
    'Length of hospital stay','Postoperative drainage volume',
    'LNMR-epRLN','NLN-epRLN','NLNM-epRLN','Prelaryngeal LNMR','Prelaryngeal NLNM',
    'Pretracheal LNMR','Pretracheal NLNM','Paratracheal LNMR','Paratracheal NLNM',
    'Con-Paratracheal LNMR', 'Con-Paratracheal NLNM','LNMR-prRLN','NLNM-prRLN','TCLNMR','TCNLNM','LLNMR','LNLNM'
   
]


# 分割训练集和验证集
train_data = data1.sample(frac=0.7, random_state=123)
val_data = data1.drop(train_data.index)

# 初始化 summary_table
summary_table = []

# 确保分类变量为字符串
for variable in categorical_variables:
    train_data[variable] = train_data[variable].astype(str)
    val_data[variable] = val_data[variable].astype(str)


# 函数：获取每个变量在yes和no组中的数目及百分比
def get_counts_percentages(data, variable, target_variable):
    yes_counts = data[data[target_variable] == 'Yes'][variable].value_counts()
    no_counts = data[data[target_variable] == 'No'][variable].value_counts()
    total_yes = yes_counts.sum()
    total_no = no_counts.sum()
    
    yes_summary = {k: f"{v} ({v/total_yes*100:.3f}%)" for k, v in yes_counts.items()}
    no_summary = {k: f"{v} ({v/total_no*100:.3f}%)" for k, v in no_counts.items()}
    
    return yes_summary, no_summary

# 处理分类变量
for variable in categorical_variables:
    if variable in train_data.columns:
        # 训练集
        train_yes_summary, train_no_summary = get_counts_percentages(train_data, variable, "LNM-epRLN")
        
        # 内验证集
        val_yes_summary, val_no_summary = get_counts_percentages(val_data, variable, "LNM-epRLN")
        

        
        # 卡方检验计算 p 值
        combined_counts_train = pd.crosstab(train_data[variable], train_data["LNM-epRLN"])
        chi2_train, train_p_value, _, _ = chi2_contingency(combined_counts_train)
        
        combined_counts_val = pd.crosstab(val_data[variable], val_data["LNM-epRLN"])
        chi2_val, val_p_value, _, _ = chi2_contingency(combined_counts_val)

        
        summary_table.append({
            "变量名称": variable, 
            "训练集:yes": "; ".join([f"{k}({v})" for k, v in train_yes_summary.items()]), 
            "训练集:no": "; ".join([f"{k}({v})" for k, v in train_no_summary.items()]), 
            "训练集p值": round(train_p_value, 3),
            "内验证集:yes": "; ".join([f"{k}({v})" for k, v in val_yes_summary.items()]), 
            "内验证集:no": "; ".join([f"{k}({v})" for k, v in val_no_summary.items()]), 
            "内验证集p值": round(val_p_value, 3),

        })

# 处理数值变量
for variable in numeric_variables:
    if variable in train_data.columns:
        # 训练集
        train_yes = train_data[train_data["LNM-epRLN"] == 'Yes'][variable].dropna()
        train_no = train_data[train_data["LNM-epRLN"] == 'No'][variable].dropna()
        train_yes_mean = train_yes.mean()
        train_yes_sd = train_yes.std()
        train_no_mean = train_no.mean()
        train_no_sd = train_no.std()
        train_summary_yes = f"{train_yes_mean:.3f} ± {train_yes_sd:.3f}"
        train_summary_no = f"{train_no_mean:.3f} ± {train_no_sd:.3f}"
        
        # 内验证集
        val_yes = val_data[val_data["LNM-epRLN"] == 'Yes'][variable].dropna()
        val_no = val_data[val_data["LNM-epRLN"] == 'No'][variable].dropna()
        val_yes_mean = val_yes.mean()
        val_yes_sd = val_yes.std()
        val_no_mean = val_no.mean()
        val_no_sd = val_no.std()
        val_summary_yes = f"{val_yes_mean:.3f} ± {val_yes_sd:.3f}"
        val_summary_no = f"{val_no_mean:.3f} ± {val_no_sd:.3f}"
        
     
        # ANOVA 计算 p 值
        _, train_p_value = f_oneway(train_yes, train_no)
        _, val_p_value = f_oneway(val_yes, val_no)

        
        summary_table.append({
            "变量名称": variable, 
            "训练集:yes": train_summary_yes, 
            "训练集:no": train_summary_no, 
            "训练集p值": round(train_p_value, 3),
            "内验证集:yes": val_summary_yes, 
            "内验证集:no": val_summary_no, 
            "内验证集p值": round(val_p_value, 3),

        })

# 转换为 DataFrame 并导出 CSV
summary_df = pd.DataFrame(summary_table)
summary_df.to_csv("/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/1.描述性统计/1 LNM-epRLN在2组数据的单因素分析.csv", index=False, encoding='utf-8-sig')




# %%
#0.3全部数据的单变量分析
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, f_oneway

# 读取数据
data1 = pd.read_csv("/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.2.csv")

# 分类变量
categorical_variables = [
    'Age','Sex','BMI','Tumor border','Aspect ratio','Composition','Internal echo pattern','Internal echo homogeneous',
    'Calcification','Tumor internal vascularization','Tumor Peripheral blood flow','Location',
    'BRAF','Concurrent benign tumor','Mulifocality','Hashimoto','mETE','gETE','Tumor stage',
    'Dorsal involvement','Postoperative bleeding','Recurrent laryngeal nerve injury',
    'Hypoparathyroidism','Chyle leak',
    'Prelaryngeal LNM','Pretracheal LNM',
    'Paratracheal LNM','Con-Paratracheal LNM',
    'LNM-prRLN','TCLNM','LLNM',
]

# 数值变量
numeric_variables = ['age','bmi','Size',
    'Total cholesterol','Triglycerides','HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine',
    'TG','T3','T4','TSH','TRAB','TPO',
    'Intraoperative bleeding','Duration of surgery',
    'Length of hospital stay','Postoperative drainage volume',
    'LNMR-epRLN','NLN-epRLN','NLNM-epRLN','Prelaryngeal LNMR','Prelaryngeal NLNM',
    'Pretracheal LNMR','Pretracheal NLNM','Paratracheal LNMR','Paratracheal NLNM',
    'Con-Paratracheal LNMR', 'Con-Paratracheal NLNM','LNMR-prRLN','NLNM-prRLN','TCLNMR','TCNLNM','LLNMR','LNLNM'
]


# 合并所有数据集
all_data = pd.concat([data1,], ignore_index=True)

# 保存整合后的总数据集
all_data.to_csv("/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.所有总F.csv", index=False, encoding='utf-8-sig')

# 初始化 summary_table
summary_table = []

# 确保分类变量为字符串
for variable in categorical_variables:
    all_data[variable] = all_data[variable].astype(str)

# 函数：获取每个变量在yes和no组中的数目及百分比
def get_counts_percentages(data, variable, target_variable):
    yes_counts = data[data[target_variable] == 'Yes'][variable].value_counts()
    no_counts = data[data[target_variable] == 'No'][variable].value_counts()
    total_yes = yes_counts.sum()
    total_no = no_counts.sum()
    
    yes_summary = {k: f"{v} ({v/total_yes*100:.3f}%)" for k, v in yes_counts.items()}
    no_summary = {k: f"{v} ({v/total_no*100:.3f}%)" for k, v in no_counts.items()}
    
    return yes_summary, no_summary

# 处理分类变量
for variable in categorical_variables:
    if variable in all_data.columns:
        # 总数据集
        total_yes_summary, total_no_summary = get_counts_percentages(all_data, variable, "LNM-epRLN")
        
        # 卡方检验计算 p 值
        combined_counts_total = pd.crosstab(all_data[variable], all_data["LNM-epRLN"])
        chi2_total, total_p_value, _, _ = chi2_contingency(combined_counts_total)
        
        summary_table.append({
            "变量名称": variable, 
            "总数据集:yes": "; ".join([f"{k}({v})" for k, v in total_yes_summary.items()]), 
            "总数据集:no": "; ".join([f"{k}({v})" for k, v in total_no_summary.items()]), 
            "总数据集p值": round(total_p_value, 3)
        })

# 处理数值变量
for variable in numeric_variables:
    if variable in all_data.columns:
        # 总数据集
        total_yes = all_data[all_data["LNM-epRLN"] == 'Yes'][variable].dropna()
        total_no = all_data[all_data["LNM-epRLN"] == 'No'][variable].dropna()
        total_yes_mean = total_yes.mean()
        total_yes_sd = total_yes.std()
        total_no_mean = total_no.mean()
        total_no_sd = total_no.std()
        total_summary_yes = f"{total_yes_mean:.3f} ± {total_yes_sd:.3f}"
        total_summary_no = f"{total_no_mean:.3f} ± {total_no_sd:.3f}"
        
        # ANOVA 计算 p 值
        _, total_p_value = f_oneway(total_yes, total_no)
        
        summary_table.append({
            "变量名称": variable, 
            "总数据集:yes": total_summary_yes, 
            "总数据集:no": total_summary_no, 
            "总数据集p值": round(total_p_value, 3)
        })

# 转换为 DataFrame 并导出 CSV
summary_df = pd.DataFrame(summary_table)
summary_df.to_csv("/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/1.描述性统计/2.LNM-epRLN的总单因素分析.csv", index=False, encoding='utf-8-sig')



# %%
!pip install pandas scikit-learn matplotlib
#安装包
!pip install -U scikit-learn
##安装pandas的包用于数据的读取与纳入
!pip install pandas


# %% [markdown]
# 导入数据-----

# %%
#2、数据规范化
#指定pandas为pd方便后续数据的读取
import pandas as pd

# %%

data=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.原.csv')
data.head

# %% [markdown]
# 1、分类变量的编码

# %%
#1、分类变量的编码
data.head


# %%
#1.1找出分类型的变量
data_category = data.select_dtypes(include=['object'])

# %%
#1.2查看
data_category

# %%
#1.3把分类之后的变量与之前的拼接在一起,这一步是在找剩下了的数值型变量
data_Number=data.select_dtypes(exclude=['object'])

# %%
#1.4查看数值型的变量有哪些
data_Number

# %%
#1.5看看数值型的变量名字
data_Number.columns.values

# %%
#1.6整合编码
from sklearn.preprocessing import OrdinalEncoder

# 创建并拟合编码器
encoder = OrdinalEncoder()
encoder.fit(data_category)

# 将分类变量进行编码转换
data_category_enc = pd.DataFrame(encoder.transform(data_category), columns=data_category.columns)



# %%
#1.7加载表头
data_category_enc

# %%
#1.8查看某一变量是否正确
data_category_enc['Age'].value_counts()

# %%
#1.9看之前的变量名字
data_category['Age'].value_counts()

# %%
#1.10将表格拼回去
data_enc=pd.concat([data_category_enc,data_Number],axis=1)
#axis=0为纵向拼接 axis=1是按列拼接

# %%
#1.11编码完成
data_enc

# %%
#1.12将新的编码后的数据输入文件夹中
data_enc.to_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码后.csv')

# %% [markdown]
# 2、缺失值插补--多重插补法

# %%
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import numpy as np

# 读取数据/Users/zj/Desktop/4.机器学习新/5.ptmc/0.数据/2.V1编码后.csv
data_enc = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码后.csv')

# 将分类变量转换为数值类型
categorical_cols = [
    'Prelaryngeal LNM',
    'Con-Paratracheal LNM',
    'LNM-prRLN','LLNM',]
for col in categorical_cols:
    data_enc[col] = data_enc[col].astype('category').cat.codes

# 定义所有包含缺失值的变量
all_cols_with_na = categorical_cols + ['Triglycerides','HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine',
    'TG','T3','T4','TSH','TRAB','TPO','Prelaryngeal LNMR','Prelaryngeal NLNM',
    'Con-Paratracheal LNMR', 'Con-Paratracheal NLNM','LNMR-prRLN','NLNM-prRLN','LLNMR','LNLNM']

# 使用IterativeImputer进行插补
imputer = IterativeImputer(random_state=0)
data_enc[all_cols_with_na] = imputer.fit_transform(data_enc[all_cols_with_na])

# 确保分类变量的值在合理范围内，并转换回类别类型
for col in categorical_cols:
    data_enc[col] = data_enc[col].round().astype('int').clip(lower=0, upper=data_enc[col].nunique() - 1).astype('category')

# 确保比例变量在0到1之间
ratio_cols = ['Prelaryngeal LNMR', 'Con-Paratracheal LNMR', 'LNMR-prRLN','LLNMR',]
data_enc[ratio_cols] = data_enc[ratio_cols].clip(lower=0, upper=1)

# 确保计数变量为非负整数
count_cols = ['Triglycerides','HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine',
    'TG','T3','T4','TSH','TRAB','TPO','Prelaryngeal NLNM',
    'Con-Paratracheal NLNM','NLNM-prRLN','LNLNM']
data_enc[count_cols] = data_enc[count_cols].clip(lower=0).round().astype(int)

# 保存处理后的数据
data_enc.to_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补后.csv', index=False)


# %% [markdown]
# 3、数值数据矫正和归一化

# %%
#1.3数值数据校准和归一化
data_encImpute=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补后.csv')

# %%
data_scale=data_encImpute

# %%
#3.1
target=data_encImpute['LNM-epRLN'].astype(int)


# %%
##3.2
target.value_counts()

# %%
from sklearn import preprocessing

# %%
#第一种方法
scaler=preprocessing.StandardScaler()
data_scaled=pd.DataFrame(scaler.fit_transform(data_scale))
data_scaled.columns=data_scale.columns

# %%
data_scaled


# %%
#第二种方法
scaler=preprocessing.RobustScaler()
data_scaled=pd.DataFrame(scaler.fit_transform(data_scale))
data_scaled.columns=data_scale.columns

# %%
data_scaled

# %%
#第三种方法
scaler=preprocessing.MinMaxScaler()
data_scaled=pd.DataFrame(scaler.fit_transform(data_scale))
data_scaled.columns=data_scale.columns

# %%
data_scaled

# %%
#将矫正后的数据保存下来
data_scaled.to_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')

# %% [markdown]
# 4、降维（减少因子之间的多重共线性的问题）

# %%
data=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')

# %%
#查看特征变量
data.iloc[:,[0,2,4]]

# %%
data.shape

# %%
data.info()

# %% [markdown]
# #4.1移除低方差特征

# %%
data=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')


#4.1移除方差特征
data_feature = data[['Age','Sex','BMI','Tumor border','Aspect ratio','Composition','Internal echo pattern','Internal echo homogeneous',
                     'Calcification','Tumor internal vascularization','Tumor Peripheral blood flow','Location','Triglycerides',
                     'HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine','TG','T3','T4','TSH','TRAB','TPO','BRAF',
                     'Concurrent benign tumor','Mulifocality','Hashimoto','mETE','gETE','Dorsal involvement','Postoperative bleeding',
                     'Recurrent laryngeal nerve injury','Hypoparathyroidism','Chyle leak','Prelaryngeal LNM','Prelaryngeal LNMR',
                     'Pretracheal LNM','Paratracheal LNM','Con-Paratracheal LNM','Con-Paratracheal LNMR','Con-Paratracheal NLNM','LNM-prRLN',
                     'LNMR-prRLN','NLNM-prRLN','TCLNM',
                     'age','bmi','Size','Total cholesterol','Tumor stage','Prelaryngeal NLNM','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]


data_target=data['LNM-epRLN']



# %%
from sklearn.feature_selection import VarianceThreshold


# 创建方差阈值选择器
sel = VarianceThreshold(threshold=(.82 * (1 - .82))) #如果觉得不够可以把特征筛选选大或者选小

# 应用方差阈值选择器到数据
data_sel = sel.fit_transform(data)


# %%
data_sel

# %%
a=sel.get_support(indices=True)

# %%

a

# %%

data.iloc[:,a]

# %%
data_sel=data.iloc[:,a]

# %%
data_sel.info()

# %% [markdown]
# #4.2单变量特征的选择

# %%
#单变量特征选择
from sklearn.feature_selection import SelectKBest, chi2



# %%

data=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')


#4.1移除方差特征
data_feature = data[['Age','Sex','BMI','Tumor border','Aspect ratio','Composition','Internal echo pattern','Internal echo homogeneous',
                     'Calcification','Tumor internal vascularization','Tumor Peripheral blood flow','Location','Triglycerides',
                     'HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine','TG','T3','T4','TSH','TRAB','TPO','BRAF',
                     'Concurrent benign tumor','Mulifocality','Hashimoto','mETE','gETE','Dorsal involvement','Postoperative bleeding',
                     'Recurrent laryngeal nerve injury','Hypoparathyroidism','Chyle leak','Prelaryngeal LNM','Prelaryngeal LNMR',
                     'Pretracheal LNM','Paratracheal LNM','Con-Paratracheal LNM','Con-Paratracheal LNMR','Con-Paratracheal NLNM','LNM-prRLN',
                     'LNMR-prRLN','NLNM-prRLN','TCLNM',
                     'age','bmi','Size','Total cholesterol','Tumor stage','Prelaryngeal NLNM','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM'
    
    ]]


data_target=data['LNM-epRLN']
data_feature.shape
data_target.unique()#二分类

# %%
set_kit=SelectKBest(chi2,k=13)#选取k值最高的10(5)个元素
data_sel=set_kit.fit_transform(data_feature,data_target)
data_sel.shape

# %%
a=set_kit.get_support(indices=True)

# %%
a

# %%
data_sel=data_feature.iloc[:,a]

# %%
data_sel

# %%
data_sel.info()

# %% [markdown]
# #4.3递归特征消除RFE---线性模型。

# %%
#递归特征消除
from sklearn.feature_selection import RFE, RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR #知识向量回归模型
from sklearn.model_selection import cross_val_score #知识向量回归模型


# %%
ddata=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')


#4.1移除方差特征
data_feature = data[['Age','Sex','BMI','Tumor border','Aspect ratio','Composition','Internal echo pattern','Internal echo homogeneous',
                     'Calcification','Tumor internal vascularization','Tumor Peripheral blood flow','Location','Triglycerides',
                     'HDL','LDL','ApoA1','ApoB','Lipoprotein','Blood glucose','Urinary iodine','TG','T3','T4','TSH','TRAB','TPO','BRAF',
                     'Concurrent benign tumor','Mulifocality','Hashimoto','mETE','gETE','Dorsal involvement','Postoperative bleeding',
                     'Recurrent laryngeal nerve injury','Hypoparathyroidism','Chyle leak','Prelaryngeal LNM','Prelaryngeal LNMR',
                     'Pretracheal LNM','Paratracheal LNM','Con-Paratracheal LNM','Con-Paratracheal LNMR','Con-Paratracheal NLNM','LNM-prRLN',
                     'LNMR-prRLN','NLNM-prRLN','TCLNM',
                     'age','bmi','Size','Total cholesterol','Tumor stage','Prelaryngeal NLNM','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM'
    ]]




data_feature.shape
data_target=data['LNM-epRLN']
data_target.unique()#二分类

# %%
estimator=SVR(kernel='linear')
sel=RFE(estimator,n_features_to_select=13,step=1) #筛选出的变量，每递增一次就要删除一个特征，把权重最低的删掉

# %%
data_target=data['LNM-epRLN']
data_target.unique()#二分类

# %%
sel.fit(data_feature,data_target)#跑得太久，1个小时以上，要跑过的导入进去

# %%
a=sel.get_support(indices=True)

# %%
a

# %%
data_sel=data_feature.iloc[:,a]

# %%
data_sel

# %%
data_sel.info()

# %% [markdown]
# #4.4RFECV-结合了交叉验证

# %%
#RFECV
from sklearn.feature_selection import RFE, RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR #知识向量回归模型
from sklearn.model_selection import cross_val_score #知识向量回归模型

# %%

RFC_ = RandomForestClassifier()  # 随机森林
RFC_.fit(data_sel, data_target)  # 拟合模型
c = RFC_.feature_importances_  # 特征重要性
print('重要性：')
print(c)

# %%

selector = RFECV(RFC_, step=1, cv=10,min_features_to_select=10)  # 采用交叉验证cv就是10倍交叉验证，每次排除一个特征，筛选出最优特征
selector.fit(data_sel, data_target)
X_wrapper = selector.transform(data_sel)  # 最优特征
score = cross_val_score(RFC_, X_wrapper, data_target, cv=5).mean()  # 最优特征分类结果
print(score)
print('最佳数量和排序')
print(selector.support_)
print(selector.n_features_)
print(selector.ranking_)


# %%
print(selector.support_)
feature_names = data_sel.columns
selected_features = feature_names[selector.support_]
print(selected_features)
print(selector.ranking_)

# %%
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.bar(range(len(selector.ranking_)), selector.ranking_)
plt.xticks(range(len(selector.ranking_)), feature_names, rotation=90)
plt.xlabel('Feature')
plt.ylabel('Ranking')
plt.title('Feature Importance Ranking')
plt.show()

# %%
!pip install matplotlib
import matplotlib.pyplot as plt
#绘图：

score = []
best_score = 0
best_features = 0

for i in range(1, 8):
    X_wrapper = RFE(RFC_, n_features_to_select=i, step=1).fit_transform(data_sel, data_target)  # 最优特征
    once = cross_val_score(RFC_, X_wrapper, data_target, cv=10).mean()
    score.append(once)
    
    if once > best_score:
        best_score = once
        best_features = i
    
    print("当前最高得分:", best_score)
    print("最佳特征数量:", best_features)
    print("得分列表:", score)
    
plt.figure(figsize=[20, 5])
plt.plot(range(1, 8), score)
plt.show()
from sklearn.model_selection import StratifiedKFold
rfecv=RFECV(estimator=RFC_,step=1,cv=StratifiedKFold(2),scoring='accuracy')
rfecv.fit(data,data_target)
print("最优特征数量：%d" % rfecv.n_features_)
print("选择的特征：", rfecv.support_)
print("特征排名：", rfecv.ranking_)
print("Optimal number of features: %d" % selector.n_features_)

# plot number of features vs. cross-validation scores
plt.figure()
plt.xlabel("Number of features selected")
plt.ylabel("Cross-validation score (number of correct classifications)")
plt.plot(range(1, len(selector.cv_results_['mean_test_score']) + 1), selector.cv_results_['mean_test_score'])
plt.show()
print("Optimal number of features: %d" % rfecv.n_features_)

# plot number of features vs. cross-validation scores
plt.figure()
plt.xlabel("Number of features selected")
plt.ylabel("Cross-validation score (number of correct classifications)")
plt.plot(range(1, len(rfecv.cv_results_['mean_test_score']) + 1), rfecv.cv_results_['mean_test_score'])
plt.show()

# %%
rfecv.get_support(indices=True)

# %%
a

# %%
data.iloc[:,a]

# %%
data_sel=data.iloc[:,a]

# %%
data_sel.info()

# %% [markdown]
# #4.5基于L1范数的特征选取-seleformodel 模型特征选择-----分类的线性回归，SVM LINEARSVC

# %%
#L1-base
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression #知识向量回归模型
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold

# %%
clf = LogisticRegression()
clf.fit(data_feature, data_target)

model = SelectFromModel(clf, prefit=True)
data_new = model.transform(data_feature)

# %%
model.get_support(indices=True)

# %%
a=model.get_support(indices=True)

# %%
data_features=pd.DataFrame(data_feature)
data_features.columns=data_feature.columns

# %%
data_featurenew=data_features.iloc[:,a]


# %%
data_featurenew

# %%
data_featurenew.info()

# %% [markdown]
# #4.6基于树模型--

# %%
#tree-base

ddata=pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')


#4.1移除方差特征
data_feature = data[['Age','Sex','Internal echo homogeneous',
                     'Calcification','Tumor internal vascularization','Tumor Peripheral blood flow','Location','BRAF',
                     'Concurrent benign tumor','Mulifocality','mETE','gETE','Prelaryngeal LNM','Prelaryngeal LNMR',
                     'Pretracheal LNM','Paratracheal LNM','Con-Paratracheal LNM','Con-Paratracheal LNMR','Con-Paratracheal NLNM','LNM-prRLN',
                     'LNMR-prRLN','NLNM-prRLN','TCLNM',
                     'age','Size','Prelaryngeal NLNM','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM'
    
    ]]




data_feature.shape
data_target=data['LNM-epRLN']
data_target.unique()#二分类

# %%
clf = ExtraTreesClassifier()
clf.fit(data_feature, data_target)
clf.feature_importances_

# %%
model=SelectFromModel(clf,prefit=True)
x_new=model.transform(data_feature)

# %%
x_new


# %%
model.get_support(indices=True)

# %%
a=model.get_support(indices=True)

# %%
data_features=pd.DataFrame(data_feature)
data_features.columns=data_feature.columns
data_featurenew=data_features.iloc[:,a]

# %%
data_featurenew

# %%
data_featurenew.info()

# %% [markdown]
# 筛选变量

# %%
pip install numpy pandas scikit-learn matplotlib xgboost lightgbm catboost shap seaborn


# %%
pip install rpart

# %%
####看这里
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import numpy as np
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, roc_auc_score, average_precision_score, cohen_kappa_score, brier_score_loss
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import AdaBoostClassifier
# 加载数据
train_data = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')

# 提取特征和目标
feature_cols = ['Age','Sex','Tumor internal vascularization','Tumor Peripheral blood flow','Mulifocality',
                'Hashimoto', 'Pretracheal LNM','Paratracheal LNM','Con-Paratracheal LNMR','LNMR-prRLN', 'TCLNM',]
target_col = 'LNM-epRLN'

train_features = train_data[feature_cols]
train_target = train_data[target_col]

# 数值变量标准化
num_cols = ['Con-Paratracheal LNMR','LNMR-prRLN',]
cat_cols = ['Age','Sex','Tumor internal vascularization','Tumor Peripheral blood flow',
            'Mulifocality','Hashimoto', 'Pretracheal LNM','Paratracheal LNM','TCLNM',]

scaler = MinMaxScaler()
train_features[num_cols] = scaler.fit_transform(train_features[num_cols])

# 分为训练集和验证集
class_x_tra, class_x_test, class_y_tra, class_y_test = train_test_split(train_features, train_target, test_size=0.3, random_state=2)

# 定义模型和参数空间
model_param_grid = {
    'Logistic Regression': (LogisticRegression(random_state=33), {'C': [0.01, 0.1, 1, 10, 100]}),
    'Decision Tree': (DecisionTreeClassifier(random_state=33), {'max_depth': [1, 3, 5], 'min_samples_split': [1, 3, 5], 'min_samples_leaf': [1, 2, 3]}),
    'Random Forest': (RandomForestClassifier(random_state=33), {'n_estimators': [1, 10, 20], 'max_depth': [1, 2, 3], 'min_samples_split': [1, 3, 5]}),
    'Extra Trees': (ExtraTreesClassifier(random_state=33), {'n_estimators': [1, 2, 3], 'max_depth': [1, 2, 3], 
                                                            'min_samples_split': [1, 2, 3], 'min_samples_leaf': [1, 2, 3], 'max_features': ['sqrt', 'log2', None]}),
    'XGBoost': (XGBClassifier(use_label_encoder=False, eval_metric='auc', random_state=33), { 'n_estimators': [50, 100, 200],'max_depth': [5, 7, 10],'learning_rate': [0.01, 0.05, 0.1],
                                                                                             'subsample': [0.8, 1.0],'gamma': [0, 0.1, 0.5],'colsample_bytree': [0.8, 0.9,1.0],
                                                                                             'min_child_weight': [1, 10],'scale_pos_weight': [1, 10],'reg_alpha': [0, 0.5],
                                                                                             'reg_lambda': [0,0.5]}), 
    'Support Vector Machine': (SVC(probability=True, random_state=33), {'C': [0.0000001, 0.001,], 'kernel': ['linear', 'rbf']}),
    'K-Nearest Neighbors': (KNeighborsClassifier(), {'n_neighbors': [10, 20, 30],'weights': ['uniform'],'algorithm': ['ball_tree', 'kd_tree']}),
    'Neural Network': (MLPClassifier(random_state=33), {'hidden_layer_sizes': [(10,), (20,), (50,)], 'activation': ['relu', 'tanh'], 'solver': ['adam', 'sgd']}),
    'Gaussian Naive Bayes': (GaussianNB(), {}),
}

# 定义颜色列表
colors = [
    '#FF6F6F',    
    '#FF4F4F',    
    '#FFBF80',  
    '#FF7F00',    
    '#FFFF80',  
    '#80FF80',  
    '#80B3FF',  
    '#B380FF',   
    '#D3D3D3',  
]


# 初始化最佳AUC和最佳模型
best_auc = 0
best_model_name = ''
best_model = None

# 创建评价指标的空列表
train_accuracy_scores = []
train_auc_scores = []
train_precision_scores = []
train_specificity_scores = []
train_sensitivity_scores = []
train_npv_scores = []
train_ppv_scores = []
train_recall_scores = []
train_f1_scores = []
train_fpr_scores = []
train_rmse_scores = []
train_r2_scores = []
train_mae_scores = []
train_tn_scores = []
train_fp_scores = []
train_fn_scores = []
train_tp_scores = []
train_lift_scores = []
train_brier_scores = []
train_kappa_scores = []
# 拟合模型并绘制训练集的ROC曲线
plt.figure(figsize=(8, 6))

for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_train_pred_prob = best_model_temp.predict_proba(class_x_tra)[:, 1]
    else:
        y_train_pred_prob = best_model_temp.decision_function(class_x_tra)
    # 计算AUC值
    auc = roc_auc_score(class_y_tra, y_train_pred_prob)

    # 如果当前模型的AUC值是最高的，则更新最佳模型和最佳AUC
    if auc > best_auc:
        best_auc = auc
        best_model_name = name
        best_model = best_model_temp
    
    # 计算ROC曲线
    fpr, tpr, _ = roc_curve(class_y_tra, y_train_pred_prob)
    # 绘制ROC曲线
    plt.plot(fpr, tpr, color=color, label='%s (AUC = %0.3f)' % (name, auc))

     #计算其他评价指标
    train_y_pred = best_model_temp.predict(class_x_tra)
    train_accuracy = accuracy_score(class_y_tra, train_y_pred)
    train_precision = precision_score(class_y_tra, train_y_pred)
    train_cm = confusion_matrix(class_y_tra, train_y_pred)
    train_tn, train_fp, train_fn, train_tp = train_cm.ravel()
    train_specificity = train_tn / (train_tn + train_fp)
    train_sensitivity = recall_score(class_y_tra, train_y_pred)
    train_npv = train_tn / (train_tn + train_fn)
    train_ppv = train_tp / (train_tp + train_fp)
    train_recall = train_sensitivity
    train_f1 = f1_score(class_y_tra, train_y_pred)
    train_fpr = train_fp / (train_fp + train_tn)
    train_rmse = mean_squared_error(class_y_tra, y_train_pred_prob, squared=False)
    train_r2 = r2_score(class_y_tra, y_train_pred_prob)
    train_mae = mean_absolute_error(class_y_tra, y_train_pred_prob)
    train_auc = roc_auc_score(class_y_tra, y_train_pred_prob)
    train_lift = average_precision_score(class_y_tra, y_train_pred_prob) / (sum(class_y_tra) / len(class_y_tra))
    train_kappa = cohen_kappa_score(class_y_tra, train_y_pred)
    train_brier = brier_score_loss(class_y_tra, y_train_pred_prob)
    
     
    # 将评价指标添加到列表中
    train_accuracy_scores.append(train_accuracy)
    train_auc_scores.append(train_auc)
    train_precision_scores.append(train_precision)
    train_specificity_scores.append(train_specificity)
    train_sensitivity_scores.append(train_sensitivity)
    train_npv_scores.append(train_npv)
    train_ppv_scores.append(train_ppv)
    train_recall_scores.append(train_recall)
    train_f1_scores.append(train_f1)
    train_fpr_scores.append(train_fpr)
    train_rmse_scores.append(train_rmse)
    train_r2_scores.append(train_r2)
    train_mae_scores.append(train_mae)
    train_tn_scores.append(train_tn)
    train_fp_scores.append(train_fp)
    train_fn_scores.append(train_fn)
    train_tp_scores.append(train_tp)
    train_lift_scores.append(train_lift)
    train_brier_scores.append(train_brier)
    train_kappa_scores.append(train_kappa)    
plt.grid(True)
plt.plot([0, 1], [0, 1], 'k--')  # 绘制对角线
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC For Metastasis of LN.epRLN Removing variance characteristics (Train set)')
plt.legend(loc='lower right')
# 保存图像为TIFF格式
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/2.筛选特征变量/1.1-ROC All Machine Learning Algorithms-Removing variance characteristics_{dpi}dpi.{fmt}', format=fmt, dpi=dpi, bbox_inches='tight')

plt.show()
# 打印最佳模型的名称和AUC值
print(f"最佳模型: {best_model_name} with AUC = {best_auc}")
# 使用最佳模型在验证集上进行评估
if hasattr(best_model, 'predict_proba'):
    y_test_pred_prob = best_model.predict_proba(class_x_test)[:, 1]
else:
    y_test_pred_prob = best_model.decision_function(class_x_test)
# 计算验证集上的AUC值
test_auc = roc_auc_score(class_y_test, y_test_pred_prob)
# 打印验证集上的AUC值
print(f"测试集上的AUC = {test_auc}")


# 绘制验证集和外验证集的ROC曲线
fpr_test, tpr_test, _ = roc_curve(class_y_test, y_test_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='#9A4942', label='Train Set (AUC = %0.3f)' % best_auc)
plt.plot(fpr_test, tpr_test, color='#BA3E45', label='Test Set (AUC = %0.3f)' % test_auc)

plt.plot([0, 1], [0, 1], 'k--')  # 绘制对角线
plt.grid(True)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Metastasis of LN.epRLN Removing variance characteristics')
plt.legend(loc='lower right')
# 保存图像为TIFF格式
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/2.筛选特征变量/1.2-ROC All Machine Learning Algorithms-Removing variance characteristics_{dpi}dpi.{fmt}', format=fmt, dpi=dpi, bbox_inches='tight')

plt.show()
# 净收益计算函数
def calculate_net_benefit(y_true, y_prob, thresholds):
    net_benefits = []
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        n = len(y_true)
        if thresh == 1.0:  # 避免除以0
            net_benefit = 0
        else:
            net_benefit = (tp / n) - (fp / n) * (thresh / (1 - thresh))
        net_benefits.append(net_benefit)
    return net_benefits
# 决策阈值
decision_thresholds = np.linspace(0, 1, 101)
# 计算净收益
net_benefits_train = calculate_net_benefit(class_y_tra, y_train_pred_prob, decision_thresholds)
net_benefits_test = calculate_net_benefit(class_y_test, y_test_pred_prob, decision_thresholds)

# 计算所有人都进行干预时的净收益
all_positive_train = np.ones_like(class_y_tra)
all_positive_test = np.ones_like(class_y_test)

net_benefit_all_train = calculate_net_benefit(class_y_tra, all_positive_train, decision_thresholds)
net_benefit_all_test = calculate_net_benefit(class_y_test, all_positive_test, decision_thresholds)

# 绘制DCA曲线
plt.figure(figsize=(8, 6))
plt.plot(decision_thresholds, net_benefits_train, color='#9A4942', lw=2, label='Training set')
plt.plot(decision_thresholds, net_benefits_test, color='#BA3E45', lw=2, label='Test set')

plt.plot(decision_thresholds, np.zeros_like(decision_thresholds), color='darkred', lw=2, linestyle='-', label='None')
plt.xlabel('Threshold Probability', fontsize=12)
plt.ylabel('Net Benefit', fontsize=12)
plt.title('DCA for Metastasis of LN.epRLN Removing variance characteristics', fontsize=14)
plt.legend(loc="lower right", fontsize=10)
plt.grid(color='lightgray', linestyle='-', linewidth=1)
plt.xlim(0, 0.8)
plt.ylim(-0.1, 0.2)
# 保存图像为TIFF格式
formats = ['tiff']
dpis = [ 300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/2.筛选特征变量/1.3-ROC All Machine Learning Algorithms-Removing variance characteristics_{dpi}dpi.{fmt}', format=fmt, dpi=dpi, bbox_inches='tight')

plt.show()
# 打印XGBoost最佳参数
print("最佳模型的参数设置:")
print(grid_search.best_params_)
# 创建训练集评价指标的DataFrame
train_metrics_df = pd.DataFrame({
    'Model': list(model_param_grid.keys()),
    'Accuracy': train_accuracy_scores,
    'AUC': train_auc_scores,
    'Precision': train_precision_scores,
    'Specificity': train_specificity_scores,
    'Sensitivity': train_sensitivity_scores,
    'Negative Predictive Value': train_npv_scores,
    'Positive Predictive Value': train_ppv_scores,
    'Recall': train_recall_scores,
    'F1 Score': train_f1_scores,
    'False Positive Rate': train_fpr_scores,
    'RMSE': train_rmse_scores,
    'R2': train_r2_scores,
    'MAE': train_mae_scores,
    'True Negatives': train_tn_scores,
    'False Positives': train_fp_scores,
    'False Negatives': train_fn_scores,
    'True Positives': train_tp_scores,
    'Lift': train_lift_scores,
    'Brier Score': train_brier_scores,
    'Kappa': train_kappa_scores,
})
 #显示训练集评价指标DataFrame
print(train_metrics_df)

 #将训练集评价指标DataFrame导出为CSV文件
train_metrics_df.to_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/2.筛选特征变量/1.4.Removing variance characteristics.csv', index=False)


# %% [markdown]
# ##1.1.1训练集的ROC曲线

# %% [markdown]
# 最终选择的这一个版本

# %%

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import numpy as np
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, roc_auc_score, average_precision_score, cohen_kappa_score, brier_score_loss
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import AdaBoostClassifier

# 加载数据
train_data = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')

# 提取特征和目标
feature_cols = ['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']
target_col = 'LNM-epRLN'

train_features = train_data[feature_cols]
train_target = train_data[target_col]

# 数值变量标准化
num_cols = ['Con-Paratracheal LNMR','age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']
cat_cols = ['Calcification','Mulifocality','LNM-prRLN','TCLNM',]

scaler = MinMaxScaler()
train_features[num_cols] = scaler.fit_transform(train_features[num_cols])

# 分为训练集和验证集
class_x_tra, class_x_test, class_y_tra, class_y_test = train_test_split(train_features, train_target, test_size=0.3, random_state=2)

# 定义模型和参数空间
model_param_grid = {
    'Logistic Regression': (LogisticRegression(random_state=33), {'C': [0.01, 0.1, 1, 10, 100]}),
    'Decision Tree': (DecisionTreeClassifier(random_state=33), {'max_depth': [1, 3, 5], 'min_samples_split': [1, 3, 5], 'min_samples_leaf': [1, 2, 3]}),
    'Random Forest': (RandomForestClassifier(random_state=33), {'n_estimators': [1, 10, 20], 'max_depth': [1, 2, 3], 'min_samples_split': [1, 3, 5]}),
    'Extra Trees': (ExtraTreesClassifier(random_state=33), {'n_estimators': [1, 2, 3], 'max_depth': [1, 2, 3], 
                                                            'min_samples_split': [1, 2, 3], 'min_samples_leaf': [1, 2, 3], 'max_features': ['sqrt', 'log2', None]}),
    'XGBoost': (XGBClassifier(use_label_encoder=False, eval_metric='auc', random_state=33), { 'n_estimators': [50, 100, 200],'max_depth': [5, 7, 10],'learning_rate': [0.01, 0.05, 0.1],
                                                                                             'subsample': [0.8, 1.0],'gamma': [0, 0.1, 0.5],'colsample_bytree': [0.8, 0.9,1.0],
                                                                                             'min_child_weight': [1, 10],'scale_pos_weight': [1, 10],'reg_alpha': [0, 0.5],
                                                                                             'reg_lambda': [0,0.5]}), 
    'Support Vector Machine': (SVC(probability=True, random_state=33), {'C': [0.0000001, 0.001,], 'kernel': ['linear', 'rbf']}),
    'K-Nearest Neighbors': (KNeighborsClassifier(), {'n_neighbors': [10, 20, 30],'weights': ['uniform'],'algorithm': ['ball_tree', 'kd_tree']}),
    'Neural Network': (MLPClassifier(random_state=33), {'hidden_layer_sizes': [(10,), (20,), (50,)], 'activation': ['relu', 'tanh'], 'solver': ['adam', 'sgd']}),
    'Gaussian Naive Bayes': (GaussianNB(), {}),
}
# 定义颜色列表
colors = [
    '#F44336',  # Very Light Red
    '#FDD835',  # Light Pink Red
    '#1E88E5',  # Warm Light Red
    '#F06292',  # Strong Red
    '#FFAB91',
    '#00ACC1',  # Pure Red
    '#D81B60',  # Dark Red
    '#00796B',  # Darker Red
    '#6D4C41',  # Deep Red
]


# 初始化最佳AUC和最佳模型
best_auc = 0
best_model_name = ''
best_model = None

# 创建评价指标的空列表
train_accuracy_scores = []
train_auc_scores = []
train_precision_scores = []
train_specificity_scores = []
train_sensitivity_scores = []
train_npv_scores = []
train_ppv_scores = []
train_recall_scores = []
train_f1_scores = []
train_fpr_scores = []
train_rmse_scores = []
train_r2_scores = []
train_mae_scores = []
train_tn_scores = []
train_fp_scores = []
train_fn_scores = []
train_tp_scores = []
train_lift_scores = []
train_brier_scores = []
train_kappa_scores = []
# 拟合模型并绘制训练集的ROC曲线
plt.figure(figsize=(8, 6))

for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_train_pred_prob = best_model_temp.predict_proba(class_x_tra)[:, 1]
    else:
        y_train_pred_prob = best_model_temp.decision_function(class_x_tra)

    # 计算AUC值
    auc = roc_auc_score(class_y_tra, y_train_pred_prob)

    # 如果当前模型的AUC值是最高的，则更新最佳模型和最佳AUC
    if auc > best_auc:
        best_auc = auc
        best_model_name = name
        best_model = best_model_temp

    # 计算ROC曲线
    fpr, tpr, _ = roc_curve(class_y_tra, y_train_pred_prob)

    # 绘制ROC曲线
    plt.plot(fpr, tpr, color=color, label='%s (AUC = %0.3f)' % (name, auc))

     #计算其他评价指标
    train_y_pred = best_model_temp.predict(class_x_tra)
    train_accuracy = accuracy_score(class_y_tra, train_y_pred)
    train_precision = precision_score(class_y_tra, train_y_pred)
    train_cm = confusion_matrix(class_y_tra, train_y_pred)
    train_tn, train_fp, train_fn, train_tp = train_cm.ravel()
    train_specificity = train_tn / (train_tn + train_fp)
    train_sensitivity = recall_score(class_y_tra, train_y_pred)
    train_npv = train_tn / (train_tn + train_fn)
    train_ppv = train_tp / (train_tp + train_fp)
    train_recall = train_sensitivity
    train_f1 = f1_score(class_y_tra, train_y_pred)
    train_fpr = train_fp / (train_fp + train_tn)
    train_rmse = mean_squared_error(class_y_tra, y_train_pred_prob, squared=False)
    train_r2 = r2_score(class_y_tra, y_train_pred_prob)
    train_mae = mean_absolute_error(class_y_tra, y_train_pred_prob)
    train_auc = roc_auc_score(class_y_tra, y_train_pred_prob)
    train_lift = average_precision_score(class_y_tra, y_train_pred_prob) / (sum(class_y_tra) / len(class_y_tra))
    train_kappa = cohen_kappa_score(class_y_tra, train_y_pred)
    train_brier = brier_score_loss(class_y_tra, y_train_pred_prob)
    
    
    # 将评价指标添加到列表中
    train_accuracy_scores.append(train_accuracy)
    train_auc_scores.append(train_auc)
    train_precision_scores.append(train_precision)
    train_specificity_scores.append(train_specificity)
    train_sensitivity_scores.append(train_sensitivity)
    train_npv_scores.append(train_npv)
    train_ppv_scores.append(train_ppv)
    train_recall_scores.append(train_recall)
    train_f1_scores.append(train_f1)
    train_fpr_scores.append(train_fpr)
    train_rmse_scores.append(train_rmse)
    train_r2_scores.append(train_r2)
    train_mae_scores.append(train_mae)
    train_tn_scores.append(train_tn)
    train_fp_scores.append(train_fp)
    train_fn_scores.append(train_fn)
    train_tp_scores.append(train_tp)
    train_lift_scores.append(train_lift)
    train_brier_scores.append(train_brier)
    train_kappa_scores.append(train_kappa)
    
plt.grid(True)
plt.plot([0, 1], [0, 1], 'k--')  # 绘制对角线
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC For Metastasis of LN.epRLN (Train set)')
plt.legend(loc='lower right')
# 保存图像为TIFF格式

formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure1-a1-LN.epRLN-roc-Train_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# 打印最佳模型的名称和AUC值
print(f"最佳模型: {best_model_name} with AUC = {best_auc}")
# 打印最佳模型的名称和参数
print(f"最佳模型: {best_model_name}")
print("最佳模型参数设置:")
print(best_model.get_params())

# 使用最佳模型在验证集上进行评估
if hasattr(best_model, 'predict_proba'):
    y_test_pred_prob = best_model.predict_proba(class_x_test)[:, 1]
else:
    y_test_pred_prob = best_model.decision_function(class_x_test)
# 计算验证集上的AUC值
test_auc = roc_auc_score(class_y_test, y_test_pred_prob)
# 打印验证集上的AUC值
print(f"测试集上的AUC = {test_auc}")

# 绘制验证集和外验证集的ROC曲线
fpr_test, tpr_test, _ = roc_curve(class_y_test, y_test_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='red', label='Train Set (AUC = %0.3f)' % best_auc)
plt.plot(fpr_test, tpr_test, color='blue', label='Test Set (AUC = %0.3f)' % test_auc)

plt.plot([0, 1], [0, 1], 'k--')  # 绘制对角线
plt.grid(True)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Metastasis of LN.epRLN-Random Forest')
plt.legend(loc='lower right')
# 保存图像为TIFF格式
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure6-a1-LN.epRLN-roc-ALL-SET_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# 净收益计算函数
def calculate_net_benefit(y_true, y_prob, thresholds):
    net_benefits = []
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        n = len(y_true)
        if thresh == 1.0:  # 避免除以0
            net_benefit = 0
        else:
            net_benefit = (tp / n) - (fp / n) * (thresh / (1 - thresh))
        net_benefits.append(net_benefit)
    return net_benefits
# 决策阈值
decision_thresholds = np.linspace(0, 1, 101)
# 计算净收益
net_benefits_train = calculate_net_benefit(class_y_tra, y_train_pred_prob, decision_thresholds)
net_benefits_test = calculate_net_benefit(class_y_test, y_test_pred_prob, decision_thresholds)

# 计算所有人都进行干预时的净收益
all_positive_train = np.ones_like(class_y_tra)
all_positive_test = np.ones_like(class_y_test)

net_benefit_all_train = calculate_net_benefit(class_y_tra, all_positive_train, decision_thresholds)
net_benefit_all_test = calculate_net_benefit(class_y_test, all_positive_test, decision_thresholds)

# 绘制DCA曲线
plt.figure(figsize=(8, 6))
plt.plot(decision_thresholds, net_benefits_train, color='red', lw=2, label='Training set')
plt.plot(decision_thresholds, net_benefits_test, color='blue', lw=2, label='Test set')
plt.plot(decision_thresholds, net_benefit_all_test, color='gray', lw=2, linestyle='--', label='All')
plt.plot(decision_thresholds, np.zeros_like(decision_thresholds), color='darkred', lw=2, linestyle='-', label='None')
plt.xlabel('Threshold Probability', fontsize=12)
plt.ylabel('Net Benefit', fontsize=12)
plt.title('DCA for Metastasis of LN.epRLN-Random Forest', fontsize=14)
plt.legend(loc="lower right", fontsize=10)
plt.grid(color='lightgray', linestyle='-', linewidth=1)
plt.xlim(0, 0.8)
plt.ylim(-0.1, 0.25)
# 保存图像为TIFF格式
formats = ['tiff']
dpis = [ 300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure6-a2-LN.epRLN-DCA-ALL-SET_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()



# 创建训练集评价指标的DataFrame
train_metrics_df = pd.DataFrame({
    'Model': list(model_param_grid.keys()),
    'Accuracy': train_accuracy_scores,
    'AUC': train_auc_scores,
    'Precision': train_precision_scores,
    'Specificity': train_specificity_scores,
    'Sensitivity': train_sensitivity_scores,
    'Negative Predictive Value': train_npv_scores,
    'Positive Predictive Value': train_ppv_scores,
    'Recall': train_recall_scores,
    'F1 Score': train_f1_scores,
    'False Positive Rate': train_fpr_scores,
    'RMSE': train_rmse_scores,
    'R2': train_r2_scores,
    'MAE': train_mae_scores,
    'True Negatives': train_tn_scores,
    'False Positives': train_fp_scores,
    'False Negatives': train_fn_scores,
    'True Positives': train_tp_scores,
    'Lift': train_lift_scores,
    'Brier Score': train_brier_scores,
    'Kappa': train_kappa_scores,
})

# 显示训练集评价指标DataFrame
print(train_metrics_df)

# 将训练集评价指标DataFrame导出为CSV文件

# 将训练集评价指标DataFrame导出为CSV文件
train_metrics_df.to_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/0.1.LN.epRLN训练集的评价指标.csv', index=False)



# %% [markdown]
# ##1.1.3训练集的DCA曲线

# %%
#训练集的决策曲线
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score

# 定义风险阈值
thresholds = np.linspace(0, 1, 100)
tra_net_benefit = []

for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_tra_pred_prob = best_model_temp.predict_proba(class_x_tra)[:, 1]
    else:
        y_tra_pred_prob = best_model_temp.decision_function(class_x_tra)

    tra_model_net_benefit = []

    # 计算每个阈值下的净收益
    for threshold in thresholds:
        tra_predictions = (y_tra_pred_prob >= threshold).astype(int)
        tp = np.sum((class_y_tra == 1) & (tra_predictions == 1))
        fp = np.sum((class_y_tra == 0) & (tra_predictions == 1))
        fn = np.sum((class_y_tra == 1) & (tra_predictions == 0))
        tn = np.sum((class_y_tra == 0) & (tra_predictions == 0))
        
        net_benefit = (tp / len(class_y_tra)) - (fp / len(class_y_tra)) * (threshold / (1 - threshold))
        tra_model_net_benefit.append(net_benefit)
        
    tra_net_benefit.append(tra_model_net_benefit)

# 转换为数组
tra_net_benefit = np.array(tra_net_benefit)

# 计算所有人都进行干预时的净收益
tra_all_predictions = np.ones_like(class_y_tra)  # 将所有预测标记为阳性（正类）
tp_all = np.sum((class_y_tra == 1) & (tra_all_predictions == 1))
fp_all = np.sum((class_y_tra == 0) & (tra_all_predictions == 1))

net_benefit_all = (tp_all / len(class_y_tra)) - (fp_all / len(class_y_tra)) * (thresholds / (1 - thresholds))
net_benefit_none = np.zeros_like(thresholds)
names = [
    'Logistic Regression',
    'Decision Tree',
    'Random Forest',
    'Extra Trees',
    'XGBoost', 
    'Support Vector Machine',
    'K-Nearest Neighbors',
    'Neural Network',
    'Gaussian Naive Bayes',
]

# 绘制DCA曲线
for i in range(tra_net_benefit.shape[0]):
    plt.plot(thresholds, tra_net_benefit[i], color=colors[i], label=names[i])

# 绘制"None"和"All"线
plt.plot(thresholds, net_benefit_none, color='black', linestyle='-', label='None')
plt.plot(thresholds, net_benefit_all, color='gray', linestyle='--', label='All')


# 设置y轴的限制
plt.xlim(0, 0.8)
plt.ylim(-0.1,0.25)

# 设置图形属性
plt.xlabel('Threshold')
plt.ylabel('Net Benefit')
plt.title('DCA For Metastasis of LN.epRLN(Train set)')
plt.legend(loc='upper right')

# 设置背景灰色格子线
plt.grid(color='lightgray', linestyle='-', linewidth=1)

# 显示图形
# 保存图像为TIFF格式

formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure2-a1-LN.epRLN-DCA-Train_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# %% [markdown]
# ##1.1.4训练集的校准曲线

# %%
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import numpy as np

# 创建一个空列表来存储每个模型的校准曲线和 Brier Score
train_calibration_curves = []
train_brier_scores = []

# 对每个模型进行循环
for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_train_pred_prob = best_model_temp.predict_proba(class_x_tra)[:, 1]
    else:
        y_train_pred_prob = best_model_temp.decision_function(class_x_tra)

    # 计算校准曲线
    train_fraction_of_positives, train_mean_predicted_value = calibration_curve(class_y_tra, y_train_pred_prob, n_bins=10)
    train_calibration_curves.append((train_fraction_of_positives, train_mean_predicted_value, name, color))

    # 计算 Brier 分数
    train_brier_score = brier_score_loss(class_y_tra, y_train_pred_prob)
    train_brier_scores.append((name, train_brier_score))

    # 打印 Brier 分数
    print(f'{name} - Train Brier Score: {train_brier_score:.3f}')

# 绘制校准曲线和 Brier Score
fig, ax1 = plt.subplots(figsize=(10, 6))

for curve in train_calibration_curves:
    train_fraction_of_positives, train_mean_predicted_value, name, color = curve
    
    # 获取对应模型的 Brier Score
    train_brier_score = next((score for model, score in train_brier_scores if model == name), None)
    
    # 将 Brier Score 赋予线颜色标注名称的后面
    if train_brier_score is not None:
        name += f' (Train Brier Score: {train_brier_score:.3f})'
    
    ax1.plot(train_mean_predicted_value, train_fraction_of_positives, "s-", label=name, color=color)
    
# 绘制 "Perfectly calibrated" 曲线
ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    
ax1.set_ylabel("Fraction of positives")
ax1.set_xlabel("Mean predicted value")
ax1.set_ylim([-0.05, 1.05])
ax1.legend(loc="lower right")

# 设置背景灰色格子线
plt.grid(color='lightgray', linestyle='-', linewidth=1)
plt.title("Calibration Curves For Metastasis of LN.epRLN(Train set)")
plt.tight_layout()

# 保存图像
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure3-a1-LN.epRLN-CC-Train_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()


# %% [markdown]
# ##1.1.5训练集的精确召回曲线

# %%
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import numpy as np

# 初始化存储精确召回曲线和平均精确度的列表
train_precision_recall_curves = []
train_average_precision_scores = []

# 遍历每个模型
for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_train_pred_prob = best_model_temp.predict_proba(class_x_tra)[:, 1]
    else:
        y_train_pred_prob = best_model_temp.decision_function(class_x_tra)

    # 计算精确召回曲线
    train_precision, train_recall, _ = precision_recall_curve(class_y_tra, y_train_pred_prob)
    train_average_precision = average_precision_score(class_y_tra, y_train_pred_prob)

    # 存储结果
    train_precision_recall_curves.append((train_precision, train_recall, f'{name} (AUPR: {train_average_precision:.3f})', color))
    train_average_precision_scores.append((f'{name} (AUPR: {train_average_precision:.3f})', train_average_precision))

    # 打印平均精确度
    print(f'{name} - Train Average Precision: {train_average_precision:.3f}')

# 绘制精确召回曲线
fig, ax2 = plt.subplots(figsize=(10, 6))

for curve in train_precision_recall_curves:
    train_precision, train_recall, name, color = curve
    ax2.plot(train_recall, train_precision, "-", color=color, label=name)

# 添加随机猜测曲线
plt.plot([0, 1], [class_y_tra.mean(), class_y_tra.mean()], linestyle='--', color='black', label='Random Guessing')

ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_ylim([0.0, 1.05])
ax2.set_xlim([0.0, 1.0])
ax2.legend(loc="lower left")
ax2.grid(True)

# 设置背景灰色格子线
plt.grid(color='lightgray', linestyle='-', linewidth=1)
plt.title("Precision Recall Curves For Metastasis of LN.epRLN(Train set)")
plt.tight_layout()

# 保存图像
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure4-a1-LN.epRLN-PRC-Train_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()


# %% [markdown]
# 学习曲线

# %% [markdown]
# ##2.1.1验证集-内验证集的ROC曲线

# %%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import numpy as np
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, roc_auc_score, average_precision_score, cohen_kappa_score, brier_score_loss
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import AdaBoostClassifier

# 加载数据
train_data = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')

# 提取特征和目标
feature_cols = ['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']
target_col = 'LNM-epRLN'

train_features = train_data[feature_cols]
train_target = train_data[target_col]

# 数值变量标准化
num_cols = ['Con-Paratracheal LNMR','age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']
cat_cols = ['Calcification','Mulifocality','LNM-prRLN','TCLNM',]

scaler = MinMaxScaler()
train_features[num_cols] = scaler.fit_transform(train_features[num_cols])

# 分为训练集和验证集
class_x_tra, class_x_test, class_y_tra, class_y_test = train_test_split(train_features, train_target, test_size=0.3, random_state=2)

# 定义模型和参数空间
model_param_grid = {
    'Logistic Regression': (LogisticRegression(random_state=33), {'C': [0.01, 0.1, 1, 10, 100]}),
    'Decision Tree': (DecisionTreeClassifier(random_state=33), {'max_depth': [1, 3, 5], 'min_samples_split': [1, 3, 5], 'min_samples_leaf': [1, 2, 3]}),
    'Random Forest': (RandomForestClassifier(random_state=33), {'n_estimators': [1, 10, 20], 'max_depth': [1, 2, 3], 'min_samples_split': [1, 3, 5]}),
    'Extra Trees': (ExtraTreesClassifier(random_state=33), {'n_estimators': [1, 2, 3], 'max_depth': [1, 2, 3], 
                                                            'min_samples_split': [1, 2, 3], 'min_samples_leaf': [1, 2, 3], 'max_features': ['sqrt', 'log2', None]}),
    'XGBoost': (XGBClassifier(use_label_encoder=False, eval_metric='auc', random_state=33), { 'n_estimators': [50, 100, 200],'max_depth': [5, 7, 10],'learning_rate': [0.01, 0.05, 0.1],
                                                                                             'subsample': [0.8, 1.0],'gamma': [0, 0.1, 0.5],'colsample_bytree': [0.8, 0.9,1.0],
                                                                                             'min_child_weight': [1, 10],'scale_pos_weight': [1, 10],'reg_alpha': [0, 0.5],
                                                                                             'reg_lambda': [0,0.5]}), 
    'Support Vector Machine': (SVC(probability=True, random_state=33), {'C': [0.0000001, 0.001,], 'kernel': ['linear', 'rbf']}),
    'K-Nearest Neighbors': (KNeighborsClassifier(), {'n_neighbors': [10, 20, 30],'weights': ['uniform'],'algorithm': ['ball_tree', 'kd_tree']}),
    'Neural Network': (MLPClassifier(random_state=33), {'hidden_layer_sizes': [(10,), (20,), (50,)], 'activation': ['relu', 'tanh'], 'solver': ['adam', 'sgd']}),
    'Gaussian Naive Bayes': (GaussianNB(), {}),
}
# 定义颜色列表
colors = [
    '#F44336',  # Very Light Red
    '#FDD835',  # Light Pink Red
    '#1E88E5',  # Warm Light Red
    '#F06292',  # Strong Red
    '#FFAB91',
    '#00ACC1',  # Pure Red
    '#D81B60',  # Dark Red
    '#00796B',  # Darker Red
    '#6D4C41',  # Deep Red
]


# 初始化最佳AUC和最佳模型
best_auc = 0
best_model_name = ''
best_model = None
# 创建评价指标的空列表
Test_accuracy_scores = []
Test_auc_scores = []
Test_precision_scores = []
Test_specificity_scores = []
Test_sensitivity_scores = []
Test_npv_scores = []
Test_ppv_scores = []
Test_recall_scores = []
Test_f1_scores = []
Test_fpr_scores = []
Test_rmse_scores = []
Test_r2_scores = []
Test_mae_scores = []
Test_tn_scores = []
Test_fp_scores = []
Test_fn_scores = []
Test_tp_scores = []
Test_lift_scores = []
Test_brier_scores = []
Test_kappa_scores = []

# 拟合模型并绘制ROC曲线
plt.figure(figsize=(8, 6))

for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算验证集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_test_pred_prob = best_model_temp.predict_proba(class_x_test)[:, 1]
    else:
        y_test_pred_prob = best_model_temp.decision_function(class_x_test)

    # 计算AUC值
    auc = roc_auc_score(class_y_test, y_test_pred_prob)

    # 如果当前模型的AUC值是最高的，则更新最佳模型和最佳AUC
    if auc > best_auc:
        best_auc = auc
        best_model_name = name
        best_model = best_model_temp

    # 计算ROC曲线
    fpr, tpr, _ = roc_curve(class_y_test, y_test_pred_prob)

    # 绘制ROC曲线
    plt.plot(fpr, tpr, color=color, label='%s (AUC = %0.3f)' % (name, auc))

    # 计算其他评价指标
    test_y_pred = best_model_temp.predict(class_x_test)
    test_accuracy = accuracy_score(class_y_test, test_y_pred)
    test_precision = precision_score(class_y_test, test_y_pred)
    test_cm = confusion_matrix(class_y_test, test_y_pred)
    test_tn, test_fp, test_fn, test_tp = test_cm.ravel()
    test_specificity = test_tn / (test_tn + test_fp)
    test_sensitivity = recall_score(class_y_test, test_y_pred)
    test_npv = test_tn / (test_tn + test_fn)
    test_ppv = test_tp / (test_tp + test_fp)
    test_recall = test_sensitivity
    test_f1 = f1_score(class_y_test, test_y_pred)
    test_fpr = test_fp / (test_fp + test_tn)
    test_rmse = mean_squared_error(class_y_test, y_test_pred_prob, squared=False)
    test_r2 = r2_score(class_y_test, y_test_pred_prob)
    test_mae = mean_absolute_error(class_y_test, y_test_pred_prob)
    test_kappa = cohen_kappa_score(class_y_test, test_y_pred)
    test_auc = roc_auc_score(class_y_test, y_test_pred_prob)
    test_lift = average_precision_score(class_y_test, y_test_pred_prob) / (sum(class_y_test) / len(class_y_test))
    test_brier = brier_score_loss(class_y_test, y_test_pred_prob)

    # 将评价指标添加到列表中
    Test_accuracy_scores.append(test_accuracy)
    Test_auc_scores.append(auc)
    Test_precision_scores.append(test_precision)
    Test_specificity_scores.append(test_specificity)
    Test_sensitivity_scores.append(test_sensitivity)
    Test_npv_scores.append(test_npv)
    Test_ppv_scores.append(test_ppv)
    Test_recall_scores.append(test_recall)
    Test_f1_scores.append(test_f1)
    Test_fpr_scores.append(test_fpr)
    Test_rmse_scores.append(test_rmse)
    Test_r2_scores.append(test_r2)
    Test_mae_scores.append(test_mae)
    Test_tn_scores.append(test_tn)
    Test_fp_scores.append(test_fp)
    Test_fn_scores.append(test_fn)
    Test_tp_scores.append(test_tp)
    Test_lift_scores.append(test_lift)
    Test_brier_scores.append(test_brier)
    Test_kappa_scores.append(test_kappa)

plt.grid(True)
plt.plot([0, 1], [0, 1], 'k--')  # 绘制对角线

# 设置背景灰色格子线
plt.grid(color='lightgray', linestyle='-', linewidth=1)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC For Metastasis of LN.epRLN(Test set)')
plt.legend(loc='lower right')
# 保存图像为TIFF格式
formats = ['tiff']
dpis = [ 300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure1-a2-LN.epRLN-roc-Test_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# 打印最佳模型的名称和AUC值
print(f"最佳模型: {best_model_name} with AUC = {best_auc}")

# 创建训练集评价指标的DataFrame
Val_metrics_df = pd.DataFrame({
    'Model': list(model_param_grid.keys()),
    'Accuracy': Test_accuracy_scores,
    'AUC': Test_auc_scores,
    'Precision': Test_precision_scores,
    'Specificity': Test_specificity_scores,
    'Sensitivity': Test_sensitivity_scores,
    'Negative Predictive Value': Test_npv_scores,
    'Positive Predictive Value': Test_ppv_scores,
    'Recall': Test_recall_scores,
    'F1 Score': Test_f1_scores,
    'False Positive Rate': Test_fpr_scores,
    'RMSE': Test_rmse_scores,
    'R2': Test_r2_scores,
    'MAE': Test_mae_scores,
    'True Negatives': Test_tn_scores,
    'False Positives': Test_fp_scores,
    'False Negatives': Test_fn_scores,
    'True Positives':Test_tp_scores,
    'Lift': Test_lift_scores,
    'Brier Score': Test_brier_scores,
    'Kappa': Test_kappa_scores,  
})

# 显示训练集评价指标DataFrame
print(Val_metrics_df)

# 将训练集评价指标DataFrame导出为CSV文件
Val_metrics_df.to_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/0.2.测试集（内验证）的评价指标新.csv', index=False)


# %% [markdown]
# ##2.1.3验证集-内验证集的决策曲线

# %%
#内验证集的决策曲线
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score

# 定义风险阈值
thresholds = np.linspace(0, 1, 100)
test_net_benefit = []


for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_test_pred_prob = best_model_temp.predict_proba(class_x_test)[:, 1]
    else:
        y_test_pred_prob = best_model_temp.decision_function(class_x_test)

    test_model_net_benefit = []

    # 计算每个阈值下的净收益
    for threshold in thresholds:
        test_predictions = (y_test_pred_prob >= threshold).astype(int)
        tp = np.sum((class_y_test == 1) & (test_predictions == 1))
        fp = np.sum((class_y_test == 0) & (test_predictions == 1))
        fn = np.sum((class_y_test == 1) & (test_predictions == 0))
        tn = np.sum((class_y_test == 0) & (test_predictions == 0))
        
        net_benefit = (tp / len(class_y_test)) - (fp / len(class_y_test)) * (threshold / (1 - threshold))
        test_model_net_benefit.append(net_benefit)

    test_net_benefit.append(test_model_net_benefit)

# 转换为数组
test_net_benefit = np.array(test_net_benefit)

# 计算所有人都进行干预时的净收益
test_all_predictions = np.ones_like(class_y_test)  # 将所有预测标记为阳性（正类）
tp_all = np.sum((class_y_test == 1) & (test_all_predictions == 1))
fp_all = np.sum((class_y_test == 0) & (test_all_predictions == 1))

net_benefit_all = (tp_all / len(class_y_test)) - (fp_all / len(class_y_test)) * (thresholds / (1 - thresholds))
net_benefit_none = np.zeros_like(thresholds)

names = [
    'Logistic Regression',
    'Decision Tree',
    'Random Forest',
    'Extra Trees',
    'XGBoost', 
    'Support Vector Machine',
    'K-Nearest Neighbors',
    'Neural Network',
    'Gaussian Naive Bayes',
]

# 绘制DCA曲线
for i in range(test_net_benefit.shape[0]):
    plt.plot(thresholds, test_net_benefit[i], color=colors[i], label=names[i])

# 绘制"None"和"All"线
plt.plot(thresholds, net_benefit_none, color='black', linestyle='-', label='None')
plt.plot(thresholds, net_benefit_all, color='gray', linestyle='--', label='All')

# 设置背景灰色格子线
plt.grid(color='lightgray', linestyle='-', linewidth=1)
# 设置y轴的限制
plt.xlim(0, 0.8)
plt.ylim(-0.1,0.15)

# 设置图形属性
plt.xlabel('Threshold')
plt.ylabel('Net Benefit')
plt.title('DCA For Metastasis of LN.epRLN(Test set)')
plt.legend(loc='upper right')

# 保存图像
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure2-a2-LN.epRLN-DCA-Test_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# %% [markdown]
# ##2.1.4验证集-内验证集的校准曲线

# %%
#内验证集的校准曲线
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from scipy.stats import ttest_ind

# 创建一个空列表来存储每个模型的校准曲线和Brier Score
test_calibration_curves = []
test_brier_scores = []

# 对每个模型进行循环
for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算训练集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_test_pred_prob = best_model_temp.predict_proba(class_x_test)[:, 1]
    else:
        y_test_pred_prob = best_model_temp.decision_function(class_x_test)

    # 计算校准曲线
    test_fraction_of_positives, test_mean_predicted_value = calibration_curve(class_y_test, y_test_pred_prob, n_bins=10)
    test_calibration_curves.append((test_fraction_of_positives, test_mean_predicted_value, name, color))

    # 计算Brier分数
    test_brier_score = brier_score_loss(class_y_test, y_test_pred_prob)
    test_brier_scores.append((name, test_brier_score))

    # 打印Brier分数
    print(f'{name} - Brier Score: {test_brier_score:.3f}')

# 绘制校准曲线和Brier Score
fig, ax1 = plt.subplots(figsize=(10, 6))

for curve in test_calibration_curves:
    test_fraction_of_positives, test_mean_predicted_value, name, color = curve
    
    # 获取对应模型的Brier Score
    test_brier_score = next((score for model, score in test_brier_scores if model == name), None)
    
    # 将Brier Score赋予线颜色标注名称的后面
    if test_brier_score is not None:
        name += f' (Brier Score: {test_brier_score:.3f})'
    
    ax1.plot(test_mean_predicted_value, test_fraction_of_positives, "s-", label=name, color=color)
    
# 绘制"Perfectly calibrated"曲线
ax1.plot([0, 1], [0, 1], "k:",label="Perfectly calibrated")
    
ax1.set_ylabel("Fraction of positives")
ax1.set_xlabel("Mean predicted value")
ax1.set_ylim([-0.05, 1.05])
ax1.legend(loc="lower right")

# 设置背景灰色格子线
plt.grid(color='lightgray', linestyle='-', linewidth=1)
plt.title("Calibration Curves For Metastasis of LN.epRLN(Test set)")
plt.tight_layout()
# 保存图像
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure3-a2-LN.epRLN-CC-Test_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# %% [markdown]
# ##2.1.5验证集-内验证集的绘制精确-召回曲线及AUPR值

# %%
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV

# 初始化存储精确召回曲线和平均精确度的列表
test_precision_recall_curves = []
test_average_precision_scores = []

# 遍历每个模型
for (name, (model, param_grid)), color in zip(model_param_grid.items(), colors):
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    # 计算测试集上的预测概率
    if hasattr(best_model_temp, 'predict_proba'):
        y_test_pred_prob = best_model_temp.predict_proba(class_x_test)[:, 1]
    else:
        y_test_pred_prob = best_model_temp.decision_function(class_x_test)

    # 计算精确召回曲线
    test_precision, test_recall, _ = precision_recall_curve(class_y_test, y_test_pred_prob)
    test_average_precision = average_precision_score(class_y_test, y_test_pred_prob)

    # 存储结果
    test_precision_recall_curves.append((test_precision, test_recall, f'{name} (AUPR: {test_average_precision:.3f})', color))
    test_average_precision_scores.append((f'{name} (AUPR: {test_average_precision:.3f})', test_average_precision))

    # 打印平均精确度
    print(f'{name} - Average Precision: {test_average_precision:.3f}')

# 绘制精确召回曲线
fig, ax2 = plt.subplots(figsize=(10, 6))

for curve in test_precision_recall_curves:
    test_precision, test_recall, name, color = curve
    ax2.plot(test_recall, test_precision, "-", color=color, label=name)

# 添加随机猜测曲线
ax2.plot([0, 1], [class_y_test.mean(), class_y_test.mean()], linestyle='--', color='black', label='Random Guessing')

ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_ylim([0.0, 1.05])
ax2.set_xlim([0.0, 1.0])
ax2.legend(loc="lower left")
ax2.grid(True)

plt.title("Precision Recall Curves For Metastasis of LN.epRLN(Test set)")
plt.tight_layout()

# 保存图像
formats = ['tiff']
dpis = [300]
for fmt in formats:
    for dpi in dpis:
        plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure4-a2-LN.epRLN-PRC-Train_{dpi}dpi.{fmt}', format=fmt, dpi=dpi)

plt.show()

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, GridSearchCV
from sklearn.metrics import roc_auc_score

def plot_learning_curve(estimator, title, X_train, y_train, X_test, y_test, cv=10, n_jobs=-1, train_sizes=np.linspace(.1, 1.0, 5)):
    """
    绘制训练集和测试集的学习曲线
    """
    plt.figure()
    plt.title(f"Learning Curve: {title}")
    plt.xlabel("Training examples")
    plt.ylabel("ROC AUC Score")
    
    # 计算学习曲线
    train_sizes, train_scores, test_scores = learning_curve(estimator, X_train, y_train, cv=cv, 
                                                            n_jobs=n_jobs, train_sizes=train_sizes, 
                                                            scoring='roc_auc')
    
    # 计算均值和标准差
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    plt.grid()
    
    # 画出阴影区域（标准差）
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std, alpha=0.1, color="red")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std, alpha=0.1, color="green")

    # 画出学习曲线
    plt.plot(train_sizes, train_scores_mean, 'o-', color="red", label=f"Train Score (Mean ROC AUC={train_scores_mean[-1]:.3f})")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="green", label=f"Test Score (Mean ROC AUC={test_scores_mean[-1]:.3f})")

    # 标注数据点
    for i, train_size in enumerate(train_sizes):
        plt.text(train_size, train_scores_mean[i], f'{train_scores_mean[i]:.3f}', color='red')
        plt.text(train_size, test_scores_mean[i], f'{test_scores_mean[i]:.3f}', color='green')

    plt.legend(loc="best")

    # 保存图片
    plt.savefig(f'/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/learning_curve_{title}.tiff', format='tiff', dpi=300, bbox_inches='tight')
    plt.show()

# 遍历所有模型并绘制学习曲线
for name, (model, param_grid) in model_param_grid.items():
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    
    best_model = grid_search.best_estimator_
    
    plot_learning_curve(best_model, name, class_x_tra, class_y_tra, class_x_test, class_y_test, cv=10, n_jobs=-1)


# %%
#模型筛选之PMRA--加上nomogram的版本绘制热图一体化
import itertools
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import numpy as np
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, roc_auc_score, average_precision_score, cohen_kappa_score, brier_score_loss
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import AdaBoostClassifier

# 加载数据
train_data = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.编码插补矫正后.csv')

# 提取特征和目标
feature_cols = ['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']
target_col = 'LNM-epRLN'

train_features = train_data[feature_cols]
train_target = train_data[target_col]

# 数值变量标准化
num_cols = ['Con-Paratracheal LNMR','age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']
cat_cols = ['Calcification','Mulifocality','LNM-prRLN','TCLNM',]

scaler = MinMaxScaler()
train_features[num_cols] = scaler.fit_transform(train_features[num_cols])

# 分为训练集和验证集
class_x_tra, class_x_test, class_y_tra, class_y_test = train_test_split(train_features, train_target, test_size=0.3, random_state=2)

# 定义模型和参数空间
model_param_grid = {
    'Logistic Regression': (RandomForestClassifier(random_state=33), {'n_estimators': [1, 10, 20], 'max_depth': [1, 3, 5], 'min_samples_split': [1, 3, 5]}), 
    'Decision Tree': (DecisionTreeClassifier(random_state=33), {'max_depth': [1, 3, 5], 'min_samples_split': [1, 3, 5], 'min_samples_leaf': [1, 2, 3]}),
    'Random Forest': (XGBClassifier(use_label_encoder=False, eval_metric='auc', random_state=33), { 'n_estimators': [50, 100, 200],'max_depth': [5, 7, 10],'learning_rate': [0.01, 0.05, 0.1],
                                                                                             'subsample': [0.8, 1.0],'gamma': [0, 0.1, 0.5],'colsample_bytree': [0.8, 0.9,1.0],
                                                                                             'min_child_weight': [1, 10],'scale_pos_weight': [1, 10],'reg_alpha': [0, 0.5],
                                                                                             'reg_lambda': [0,0.5]}), 
   
    'Extra Trees': (ExtraTreesClassifier(random_state=33), {'n_estimators': [1, 2, 3], 'max_depth': [1, 2, 3], 
                                                            'min_samples_split': [1, 2, 3], 'min_samples_leaf': [1, 2, 3], 'max_features': ['sqrt', 'log2', None]}),
    'XGBoost':  (RandomForestClassifier(random_state=33), {'n_estimators': [10, 30, 40], 'max_depth': [1, 2, 3], 'min_samples_split': [1, 3, 5]}), 
    'Support Vector Machine': (ExtraTreesClassifier(random_state=33), {}),
    'K-Nearest Neighbors': (KNeighborsClassifier(), {'n_neighbors': [10, 20, 30],'weights': ['uniform'],'algorithm': ['ball_tree', 'kd_tree']}),
    'Neural Network': (MLPClassifier(random_state=33), {'hidden_layer_sizes': [(10,), (20,), (50,)], }),
    'Gaussian Naive Bayes': (GaussianNB(), {}),}

# 进行交叉验证并存储所有模型的预测
model_results = {}
for name, (model, param_grid) in model_param_grid.items():
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=10, n_jobs=-1, scoring='roc_auc')
    grid_search.fit(class_x_tra, class_y_tra)
    best_model_temp = grid_search.best_estimator_

    if hasattr(best_model_temp, 'predict_proba'):
        y_train_pred_prob = best_model_temp.predict_proba(class_x_tra)[:, 1]
    else:
        y_train_pred_prob = best_model_temp.decision_function(class_x_tra)

    model_results[name] = y_train_pred_prob




# PMRA实现
def pmra(models_results):
    pairwise_comparisons = list(itertools.combinations(models_results.keys(), 2))
    pmra_results = []

    for model_a, model_b in pairwise_comparisons:
        y_a = models_results[model_a]
        y_b = models_results[model_b]

        wins_a = np.sum(y_a > y_b)
        wins_b = np.sum(y_a < y_b)
        total_comparisons = len(y_a)

        prob_a_win = wins_a / total_comparisons
        prob_b_win = wins_b / total_comparisons

        model = sm.Logit(np.where(y_a > y_b, 1, 0), sm.add_constant(np.abs(y_a - y_b)))
        result = model.fit(disp=False)
        wald_statistic = result.tvalues[1] ** 2
        p_value = result.pvalues[1]

        pmra_results.append({
            'model_a': model_a,
            'model_b': model_b,
            'prob_a_win': prob_a_win,
            'prob_b_win': prob_b_win,
            'wald_statistic': wald_statistic,
            'p_value': p_value
        })

    return pmra_results

# 计算PMRA
pmra_results = pmra(model_results)

# 胜率和p值矩阵生成
models = list(set([res['model_a'] for res in pmra_results] + [res['model_b'] for res in pmra_results]))
prob_matrix = pd.DataFrame(np.zeros((len(models), len(models))), index=models, columns=models)
pvalue_matrix = pd.DataFrame(np.ones((len(models), len(models))), index=models, columns=models)

for res in pmra_results:
    prob_matrix.loc[res['model_a'], res['model_b']] = res['prob_a_win']
    prob_matrix.loc[res['model_b'], res['model_a']] = res['prob_b_win']
    pvalue_matrix.loc[res['model_a'], res['model_b']] = res['p_value']
    pvalue_matrix.loc[res['model_b'], res['model_a']] = res['p_value']

np.fill_diagonal(prob_matrix.values, 0.5)
np.fill_diagonal(pvalue_matrix.values, 1)
#--------------------图-----------------------------------------
# 假设 Random Forest 是基准模型
RF_model = 'Random Forest'

# 提取与 Random Forest 相关的胜率（RF 行和列）
RF_row = prob_matrix.loc[RF_model, :]  # Random Forest 行的胜率
RF_col = prob_matrix.loc[:, RF_model]  # Random Forest 列的胜率

# 按照 RF 行和列的值对其他模型进行排序
sorted_models_by_RF = RF_row.sort_values(ascending=True).index  # 按行降序
sorted_models_by_RF = [RF_model] + [model for model in sorted_models_by_RF if model != RF_model]  # 保证 RF 在第一位

# 重新排序胜率概率矩阵和p值矩阵
prob_matrix = prob_matrix.loc[sorted_models_by_RF, sorted_models_by_RF]
pvalue_matrix = pvalue_matrix.loc[sorted_models_by_RF, sorted_models_by_RF]

# 绘制胜率概率热图
plt.figure(figsize=(10, 8))
sns.heatmap(prob_matrix, annot=True, cmap="Reds", cbar=True, fmt=".3f", linewidths=.5)
plt.title('Win Probability Heatmap For Metastasis of LN.epRLN')
plt.xlabel('model b')
plt.ylabel('model a')
plt.tight_layout()
prob_heatmap_XGB_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure1-A-LN.epRLN-win_probability_heatmap.tiff'
plt.savefig(prob_heatmap_XGB_path, dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 绘制 Wald 检验的 p 值热图
plt.figure(figsize=(10, 8))
sns.heatmap(pvalue_matrix, annot=True, cmap="Blues", cbar=True, fmt=".3f", linewidths=.5)
plt.title('Wald Test p-value Heatmap For Metastasis of LN.epRLN')
plt.xlabel('model b')
plt.ylabel('model a')
plt.tight_layout()
pvalue_heatmap_XGB_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Figure2-A-LN.epRLN-wald_pvalue_heatmap_all.tiff'
plt.savefig(pvalue_heatmap_XGB_path, dpi=300, format='tiff', bbox_inches='tight')
plt.show()
#-————————————————————————————————————————————————————————————-表--------------------------------------------
# 获取胜率排名，保留RF作为第一行
RF_model = 'Random Forest'  # 假设模型名为 'Random Forest'
df_pmra_ranking = pd.DataFrame({
    'model': prob_matrix.index,
    'P. of Win against Top Model': prob_matrix[RF_model].values,
    'Wald p-Value': pvalue_matrix[RF_model].values
})

# 排序，RF 为第一行，其他模型按降序排列
remaining_models_sorted_by_win_prob_desc = df_pmra_ranking[df_pmra_ranking['model'] != RF_model].sort_values(by='P. of Win against Top Model', ascending=False)['model'].tolist()
sorted_models_with_XGB_first = [RF_model] + remaining_models_sorted_by_win_prob_desc
df_pmra_ranking = df_pmra_ranking.set_index('model').loc[sorted_models_with_XGB_first].reset_index()

# 添加序号列
df_pmra_ranking.reset_index(drop=True, inplace=True)
df_pmra_ranking.insert(0, '序号', df_pmra_ranking.index + 1)

# 保存到CSV
csv_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/3.筛选模型曲线/Table1-LN.epRLN-pmra_ranking.csv'
df_pmra_ranking.to_csv(csv_path, index=False, encoding='utf-8-sig')

print(f"PMRA ranking table saved to {csv_path}")


# %%
#SHAP
!pip install xgboost

!pip install shap

# %%
#0.1
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {

    'max_depth':10,
    'min_samples_split': 3,  # 内部节点划分所需的最小样本数
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    'max_features': 'sqrt',  # 每棵树使用的特征数
    'bootstrap': True,  # 是否使用放回抽样
    'oob_score': False,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'n_estimators': np.linspace(50, 300, 10, dtype=int),}

# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)



# %%
#0.2
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量

    'min_samples_split': 3,  # 内部节点划分所需的最小样本数
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    'max_features': 'sqrt',  # 每棵树使用的特征数
    'bootstrap': True,  # 是否使用放回抽样
    'oob_score': False,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'max_depth': [5, 10, 20, None]}  # 树的最大深度


# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#0.3
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量
    'max_depth':10,
    
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    'max_features': 'sqrt',  # 每棵树使用的特征数
    'bootstrap': True,  # 是否使用放回抽样
    'oob_score': False,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'min_samples_split': [2, 5, 10, 20]}  # 内部节点划分所需最小样本数



# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#0.4
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量
    'max_depth':10,
    'min_samples_split': 2,  # 内部节点划分所需的最小样本数
    
    'max_features': 'sqrt',  # 每棵树使用的特征数
    'bootstrap': True,  # 是否使用放回抽样
    'oob_score': False,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'min_samples_leaf': [1, 2, 5, 10]}  # 叶子节点最小样本数




# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#0.5
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量
    'max_depth':10,
    'min_samples_split': 2,  # 内部节点划分所需的最小样本数
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    
    'bootstrap': True,  # 是否使用放回抽样
    'oob_score': False,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'max_features': ['sqrt', 'log2', None]}  # 每棵树随机采样的特征数


# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#0.6
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量
    'max_depth':10,
    'min_samples_split': 2,  # 内部节点划分所需的最小样本数
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    'max_features': 'sqrt',  # 每棵树使用的特征数
    
    'oob_score': False,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'bootstrap': [True, False]}  # 是否使用放回抽样



# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#0.7
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量
    'max_depth':10,
    'min_samples_split': 2,  # 内部节点划分所需的最小样本数
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    'max_features': 'sqrt',  # 每棵树使用的特征数
    'bootstrap': True,  # 是否使用放回抽样
    
    'random_state': 2,  # 固定随机种子
    'criterion': 'gini'  # 使用基尼系数进行分裂
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'oob_score': [True, False]}  # 是否使用袋外样本评估

# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#0.8
#0.7
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# 定义特征和目标变量
y = df['LNM-epRLN']
X = df.drop(['LNM-epRLN'], axis=1)

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 设定固定的其他超参数
other_params = {
    'n_estimators': 50,  # 固定树的数量
    'max_depth':10,
    'min_samples_split': 2,  # 内部节点划分所需的最小样本数
    'min_samples_leaf': 1,  # 叶子节点的最小样本数
    'max_features': 'sqrt',  # 每棵树使用的特征数
    'bootstrap': True,  # 是否使用放回抽样
    'oob_score': True,  # 是否计算袋外样本得分
    'random_state': 2,  # 固定随机种子
 
}

# 设定需要优化的超参数（当前仅优化 max_depth）
cv_params = {'criterion': ['gini', 'entropy']}  # 选择分裂准则


# 初始化随机森林分类器
model = RandomForestClassifier(**other_params)

# 使用 GridSearchCV 进行超参数优化
gs = GridSearchCV(estimator=model, param_grid=cv_params, scoring='roc_auc', cv=10, verbose=1, n_jobs=-1)
gs.fit(X_train, y_train)

# 输出最佳参数和最佳分数
print("参数的最佳取值：", gs.best_params_)
print("最佳模型得分:", gs.best_score_)

# %%
#shap可视化图
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {'eta': 0.027825594022071243, 'n_estimators': 162, 'gamma': 0.001, 'max_depth': 5, 'min_child_weight': 1,
                'colsample_bytree': 1.0, 'colsample_bylevel': 0.0, 'subsample': 0.5789473684210527, 'reg_lambda': 0.30000000000000004, 'reg_alpha': 1.4583333333333335,'seed': 33}

# Initialize and train the model
model = XGBClassifier(**params)
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss", eval_set=eval_set, verbose=False)

# Use SHAP to explain the model predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

# Sort features by SHAP value from largest to smallest
feature_order = np.argsort(mean_abs_shap)
sorted_features = X.columns[feature_order]
sorted_shap_values = shap_values[:, feature_order]

# Split data into metastasis (TPLNM=1) and non-metastasis (TPLNM=0)
X_metastasis = X[y == 1]
X_non_metastasis = X[y == 0]

# Calculate SHAP values for both groups
shap_values_metastasis = explainer.shap_values(X_metastasis)
shap_values_non_metastasis = explainer.shap_values(X_non_metastasis)

# Aggregating SHAP values
mean_shap_values_metastasis = np.abs(shap_values_metastasis).mean(axis=0)[feature_order]
mean_shap_values_non_metastasis = np.abs(shap_values_non_metastasis).mean(axis=0)[feature_order]

import numpy as np
import matplotlib.pyplot as plt

# 创建图形------------------------------------------------------------------条形图---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
bar_width = 0.8
index = np.arange(len(sorted_features))

# 绘制堆叠条形图
ax.barh(index, mean_shap_values_non_metastasis, bar_width, color='blue', label='Non-Metastasis (Metastasis of LN-epRLN=No)')
ax.barh(index, mean_shap_values_metastasis, bar_width, left=mean_shap_values_non_metastasis, color='red', label='Metastasis (Metastasis of LN-epRLN=Yes)')
# 设置标签和标题
ax.set_xlabel('Mean SHAP Value')
ax.set_title('Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Bar Plot')
ax.set_yticks(index)
ax.set_yticklabels(sorted_features)
# 添加图例
ax.legend()
# 调整布局以确保标签和图形不会重叠
plt.tight_layout()
# 保存图像为 TIFF 格式，设置 DPI 为 300
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F1-LNM-prRLN-combined_shap_bar_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()


# 创建 SHAP summary plot（dot plot）----------------------------------------------汇总图--------------------------------------------------------------------
shap.summary_plot(sorted_shap_values, X.iloc[:, feature_order], plot_type="dot", show=False)
# 获取当前的绘图对象
plt.gca().set_title("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Summary Plot")
# 调整布局以确保图像显示正常
plt.tight_layout()
# 保存为 TIFF 格式，路径为指定位置，命名为 figure-5-a2
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F2-LN-epRLN-summary_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()

# SHAP interaction values plot-------------------------------------交互作用图------------------------------------
# 计算 SHAP 交互作用值
shap_interaction_values = explainer.shap_interaction_values(X)
# 创建更大的图形，以便标题和特征名称能够完整显示
plt.figure(figsize=(12, 8))
# 创建 SHAP 交互作用 summary plot
shap.summary_plot(shap_interaction_values, X.iloc[:, feature_order], plot_type="dot", show=False)
# 使用 suptitle 设置左对齐的标题，x=0 表示从最左侧开始
plt.suptitle("Feature Interaction Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Interaction Values Plot ", 
             x=0.01, y=0.98, ha='left', fontsize=12)
# 调整布局和边距，确保所有内容能显示完全
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整整体布局
plt.subplots_adjust(top=0.88)  # 调整顶部边距，确保标题不与图形内容重叠
# 保存为 TIFF 格式，路径为指定位置，命名为 Figure-5-a3
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F3-LN-epRLN-interaction_plot_300dpi.jpg', format='JPEG', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()

# SHAP bar plot for all samples--------------------------------------------条形图------------------------------------------------------------
# 创建图形对象并调整尺寸
plt.figure(figsize=(12, 8))

# 生成 SHAP 条形图（bar plot）
shap.summary_plot(sorted_shap_values, X.iloc[:, feature_order], plot_type="bar", color="deeppink", show=False)

# 使用 suptitle 设置左对齐的标题，x=0 表示从最左侧开始
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Bar Plot", 
             x=0.01, y=0.98, ha='left', fontsize=12)
# 调整布局和边距，确保所有内容能显示完全
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整整体布局
plt.subplots_adjust(top=0.88)  # 调整顶部边距，确保标题不与图形内容重叠

# 保存为 TIFF 格式，路径为指定位置，命名为 Figure-5-a1.2
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F1.2-LN-epRLN-bar_plot_300dpi.JPEG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()

# 创建图形对象并调整尺寸-----------------------------------------------------决策曲线图----------------------------------------------------
plt.figure(figsize=(12, 8))

# 生成 SHAP 决策图
shap.decision_plot(explainer.expected_value, sorted_shap_values, X.iloc[:, feature_order], ignore_warnings=True, show=False)

# 使用 suptitle 设置左对齐的标题，x=0 表示从最左侧开始
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Decision Plot(All Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)

# 调整布局和边距，确保所有内容能显示完全
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整整体布局
plt.subplots_adjust(top=0.88)  # 调整顶部边距，确保标题不与图形内容重叠

# 保存为 TIFF 格式，路径为指定位置，命名为 Figure-5-a4，使用 bbox_inches='tight' 确保内容不被截断
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F4-LN-epRLN-decision_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()

#------------------------------------------随机20例的决策曲线图---------------------------------------------------------------
np.random.seed(33)

# 随机选择 20 个样本
sample_indices = np.random.choice(X_test.index, 20, replace=False)
sample_features = X_test.loc[sample_indices]

# 获取 SHAP 值
sample_shap_values = explainer.shap_values(sample_features)

# 绘制决策曲线图
plt.figure(figsize=(12, 8))
shap.decision_plot(explainer.expected_value, sample_shap_values, sample_features, ignore_warnings=True, show=False)

# 设置标题并左对齐
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Decision Plot(Random 20 Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)

# 保存为 TIFF 格式，命名为 Figure5-a5
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(top=0.88)
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F5-LN-epRLN-decision_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()


# Predict and highlight misclassified samples-----------------------错误样本图------------------------------------------
# 预测和获取错误分类样本
y_pred = model.predict(sample_features)
misclassified = y_pred != y_test.loc[sample_indices]

# 绘制错误分类样本的决策曲线
plt.figure(figsize=(12, 8))
shap.decision_plot(explainer.expected_value, sample_shap_values, sample_features, highlight=misclassified, ignore_warnings=True, show=False)

# 设置标题并左对齐
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Decision Plot(Highlighted Misclassified Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)

# 保存为 TIFF 格式，命名为 Figure5-a6
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(top=0.88)
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F6-LN-epRLN-misclassified_decision_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()

import shap #---------------------------------全样本力导图------------------------------------------------------

# 假设 'explainer', 'shap_values', 和 'X' 已经定义

# 设置保存路径
save_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F7-LN-epRLN-force_plot.html'

# 创建 SHAP 力导图并保存为 HTML
shap.save_html(save_path, shap.force_plot(explainer.expected_value, shap_values, X))

print(f"SHAP 力导图已保存为 {save_path}")



# 随机选择一个病例-------------------------------单个样本力导图------------------------------------------------------------
import shap
import matplotlib.pyplot as plt

# 假设 'explainer' 和 'X' 已经定义

# 随机选择一个病例
random_sample_index = np.random.choice(X.index, 1, replace=False)
random_sample = X.loc[random_sample_index]

# 获取该病例的 SHAP 值
random_sample_shap_values = explainer.shap_values(random_sample)

# 保存 HTML 文件路径
save_html_single_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F8-LN-epRLN-force_plot_single_case.html'
shap.save_html(save_html_single_path, shap.force_plot(explainer.expected_value, random_sample_shap_values, random_sample))

# 生成 SHAP 力导图为 matplotlib 静态图
plt.figure(figsize=(12, 8))
shap_img_single = shap.force_plot(explainer.expected_value, random_sample_shap_values, random_sample, matplotlib=True, show=False)

# 保存为 TIFF 格式
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F8-LN-epRLN-force_plot_single_case_300dpi.JPEG', format='JPEG', dpi=300, bbox_inches='tight')
plt.close()

print(f"SHAP 力导图已保存为 {save_html_single_path} (HTML) 和 TIFF 格式")



# %%
#shap可视化图
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {
    'n_estimators': 50,
    'max_depth': 10,
    'min_samples_split': 2,
    'min_samples_leaf': 1,
    'max_features': 'sqrt',
    'bootstrap': True,
    'oob_score': True,
    'random_state': 2}

# Initialize and train the model
model = XGBClassifier(**params)
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss", eval_set=eval_set, verbose=False)

# Use SHAP to explain the model predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

# Sort features by SHAP value from largest to smallest
feature_order = np.argsort(mean_abs_shap)
sorted_features = X.columns[feature_order]
sorted_shap_values = shap_values[:, feature_order]

# Split data into metastasis (TPLNM=1) and non-metastasis (TPLNM=0)
X_metastasis = X[y == 1]
X_non_metastasis = X[y == 0]

# Calculate SHAP values for both groups
shap_values_metastasis = explainer.shap_values(X_metastasis)
shap_values_non_metastasis = explainer.shap_values(X_non_metastasis)

# Aggregating SHAP values
mean_shap_values_metastasis = np.abs(shap_values_metastasis).mean(axis=0)[feature_order]
mean_shap_values_non_metastasis = np.abs(shap_values_non_metastasis).mean(axis=0)[feature_order]

import numpy as np
import matplotlib.pyplot as plt

# 创建图形------------------------------------------------------------------条形图---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
bar_width = 0.8
index = np.arange(len(sorted_features))

# 绘制堆叠条形图
ax.barh(index, mean_shap_values_non_metastasis, bar_width, color='blue', label='Non-Metastasis (Metastasis of LN-epRLN=No)')
ax.barh(index, mean_shap_values_metastasis, bar_width, left=mean_shap_values_non_metastasis, color='red', label='Metastasis (Metastasis of LN-epRLN=Yes)')
# 设置标签和标题
ax.set_xlabel('Mean SHAP Value')
ax.set_title('Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Bar Plot')
ax.set_yticks(index)
ax.set_yticklabels(sorted_features)
# 添加图例
ax.legend()
# 调整布局以确保标签和图形不会重叠
plt.tight_layout()
# 保存图像为 TIFF 格式，设置 DPI 为 300
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F1-LNM-prRLN-combined_shap_bar_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()


# 创建 SHAP summary plot（dot plot）----------------------------------------------汇总图--------------------------------------------------------------------
shap.summary_plot(sorted_shap_values, X.iloc[:, feature_order], plot_type="dot", show=False)
# 获取当前的绘图对象
plt.gca().set_title("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Summary Plot")
# 调整布局以确保图像显示正常
plt.tight_layout()
# 保存为 TIFF 格式，路径为指定位置，命名为 figure-5-a2
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F2-LN-epRLN-summary_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()

# SHAP interaction values plot-------------------------------------交互作用图------------------------------------
# 计算 SHAP 交互作用值
shap_interaction_values = explainer.shap_interaction_values(X)
# 创建更大的图形，以便标题和特征名称能够完整显示
plt.figure(figsize=(12, 8))
# 创建 SHAP 交互作用 summary plot
shap.summary_plot(shap_interaction_values, X.iloc[:, feature_order], plot_type="dot", show=False)
# 使用 suptitle 设置左对齐的标题，x=0 表示从最左侧开始
plt.suptitle("Feature Interaction Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Interaction Values Plot ", 
             x=0.01, y=0.98, ha='left', fontsize=12)
# 调整布局和边距，确保所有内容能显示完全
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整整体布局
plt.subplots_adjust(top=0.88)  # 调整顶部边距，确保标题不与图形内容重叠
# 保存为 TIFF 格式，路径为指定位置，命名为 Figure-5-a3
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F3-LN-epRLN-interaction_plot_300dpi.jpg', format='JPEG', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()

# SHAP bar plot for all samples--------------------------------------------条形图------------------------------------------------------------
# 创建图形对象并调整尺寸
plt.figure(figsize=(12, 8))

# 生成 SHAP 条形图（bar plot）
shap.summary_plot(sorted_shap_values, X.iloc[:, feature_order], plot_type="bar", color="deeppink", show=False)

# 使用 suptitle 设置左对齐的标题，x=0 表示从最左侧开始
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Bar Plot", 
             x=0.01, y=0.98, ha='left', fontsize=12)
# 调整布局和边距，确保所有内容能显示完全
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整整体布局
plt.subplots_adjust(top=0.88)  # 调整顶部边距，确保标题不与图形内容重叠

# 保存为 TIFF 格式，路径为指定位置，命名为 Figure-5-a1.2
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F1.2-LN-epRLN-bar_plot_300dpi.JPEG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()

# 创建图形对象并调整尺寸-----------------------------------------------------决策曲线图----------------------------------------------------
plt.figure(figsize=(12, 8))

# 生成 SHAP 决策图
shap.decision_plot(explainer.expected_value, sorted_shap_values, X.iloc[:, feature_order], ignore_warnings=True, show=False)

# 使用 suptitle 设置左对齐的标题，x=0 表示从最左侧开始
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Decision Plot(All Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)

# 调整布局和边距，确保所有内容能显示完全
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整整体布局
plt.subplots_adjust(top=0.88)  # 调整顶部边距，确保标题不与图形内容重叠

# 保存为 TIFF 格式，路径为指定位置，命名为 Figure-5-a4，使用 bbox_inches='tight' 确保内容不被截断
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F4-LN-epRLN-decision_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()

#------------------------------------------随机20例的决策曲线图---------------------------------------------------------------
np.random.seed(33)

# 随机选择 20 个样本
sample_indices = np.random.choice(X_test.index, 20, replace=False)
sample_features = X_test.loc[sample_indices]

# 获取 SHAP 值
sample_shap_values = explainer.shap_values(sample_features)

# 绘制决策曲线图
plt.figure(figsize=(12, 8))
shap.decision_plot(explainer.expected_value, sample_shap_values, sample_features, ignore_warnings=True, show=False)

# 设置标题并左对齐
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Decision Plot(Random 20 Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)

# 保存为 TIFF 格式，命名为 Figure5-a5
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(top=0.88)
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F5-LN-epRLN-decision_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()


# Predict and highlight misclassified samples-----------------------错误样本图------------------------------------------
# 预测和获取错误分类样本
y_pred = model.predict(sample_features)
misclassified = y_pred != y_test.loc[sample_indices]

# 绘制错误分类样本的决策曲线
plt.figure(figsize=(12, 8))
shap.decision_plot(explainer.expected_value, sample_shap_values, sample_features, highlight=misclassified, ignore_warnings=True, show=False)

# 设置标题并左对齐
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN-epRLN-Decision Plot(Highlighted Misclassified Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)

# 保存为 TIFF 格式，命名为 Figure5-a6
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(top=0.88)
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F6-LN-epRLN-misclassified_decision_plot_300dpi.JPG', format='JPEG', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()

import shap #---------------------------------全样本力导图------------------------------------------------------

# 假设 'explainer', 'shap_values', 和 'X' 已经定义

# 设置保存路径
save_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F7-LN-epRLN-force_plot.html'

# 创建 SHAP 力导图并保存为 HTML
shap.save_html(save_path, shap.force_plot(explainer.expected_value, shap_values, X))

print(f"SHAP 力导图已保存为 {save_path}")



# 随机选择一个病例-------------------------------单个样本力导图------------------------------------------------------------
import shap
import matplotlib.pyplot as plt

# 假设 'explainer' 和 'X' 已经定义

# 随机选择一个病例
random_sample_index = np.random.choice(X.index, 1, replace=False)
random_sample = X.loc[random_sample_index]

# 获取该病例的 SHAP 值
random_sample_shap_values = explainer.shap_values(random_sample)

# 保存 HTML 文件路径
save_html_single_path = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F8-LN-epRLN-force_plot_single_case.html'
shap.save_html(save_html_single_path, shap.force_plot(explainer.expected_value, random_sample_shap_values, random_sample))

# 生成 SHAP 力导图为 matplotlib 静态图
plt.figure(figsize=(12, 8))
shap_img_single = shap.force_plot(explainer.expected_value, random_sample_shap_values, random_sample, matplotlib=True, show=False)

# 保存为 TIFF 格式
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-F8-LN-epRLN-force_plot_single_case_300dpi.JPEG', format='JPEG', dpi=300, bbox_inches='tight')
plt.close()

print(f"SHAP 力导图已保存为 {save_html_single_path} (HTML) 和 TIFF 格式")

# %%

import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedKFold, cross_validate
import xgboost
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
import shap
from sklearn.model_selection import KFold
import sklearn
# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {'eta': 0.027825594022071243, 'n_estimators': 34, 'gamma': 0.001, 'max_depth': 5, 'min_child_weight': 3,
                'colsample_bytree': 1.0, 'colsample_bylevel': 0.0, 'subsample': 0.8421052631578947, 'reg_lambda': 0.30000000000000004,
                'reg_alpha': 0.20833333333333334, 'seed': 33
}


cv= KFold(n_splits=10, random_state=2, shuffle=True)
# 训练模型
for i, (train, test) in enumerate(cv.split(X_train, y_train)):
    model = XGBClassifier(**params).fit(X_train.iloc[train], y_train.iloc[train])
    
# 创建解释器
explainer = shap.TreeExplainer(model)
expected_value = explainer.expected_value

# 固定选取的20例样本
features = X.iloc[33:43]
features_display = X.loc[features.index]
shap_values = explainer.shap_values(features)

# 决策图 - 固定选取的20例样本
plt.figure(figsize=(12, 8))
shap.decision_plot(expected_value, shap_values, features_display, feature_order=feature_order, show=False)
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLNs-Decision Plot(Random 20 Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(top=0.88)
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-a5.2-LN.epRLN-decision_plot_random_20_samples_300dpi.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# 预测并找出错误分类的样本
y_pred = (shap_values.sum(1) + expected_value) > 0
misclassified = y_pred != y[33:43]

# 决策图 - 高亮显示错误分类的样本
plt.figure(figsize=(12, 8))
shap.decision_plot(expected_value, shap_values, features_display, highlight=misclassified, feature_order=feature_order, show=False)
plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-Decision Plot(Highlighted Misclassified Samples)", 
             x=0.01, y=0.98, ha='left', fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(top=0.88)
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-a6.2-LN.epRLN-decision_plot_misclassified_samples_300dpi.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()


import numpy as np
import shap
import matplotlib.pyplot as plt

# ----------------------------------------------------错误例示例----------------------------------------------------------

# 找出错误分类的样本
y_pred = (shap_values.sum(1) + expected_value) > 0
misclassified = y_pred != y[33:43]

# 找到错误分类的第一个样本
misclassified_indices = np.where(misclassified)[0]
if len(misclassified_indices) > 0:
    misclassified_sample_index = misclassified_indices[0]
    misclassified_features = features_display.iloc[[misclassified_sample_index]]
    misclassified_shap_values = shap_values[misclassified_sample_index]

    # 绘制并保存单个错误分类样本的决策图，并展示虚线
    plt.figure(figsize=(12, 8))
    shap.decision_plot(expected_value, misclassified_shap_values, misclassified_features, 
                       highlight=0, show=False)  # 使用 highlight=0 以虚线展示错误样本
    plt.suptitle("Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-Decision Plot(Misclassified Sample)", 
                 x=0.01, y=0.98, ha='left', fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.subplots_adjust(top=0.88)
    plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/Figure5-a7-LN.epRLN-decision_plot_misclassified_sample_300dpi.tiff', format='tiff', dpi=300, bbox_inches='tight')
    plt.show()
else:
    print("No misclassified samples found!")




# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {'eta': 0.027825594022071243, 'n_estimators': 34, 'gamma': 0.001, 'max_depth': 5, 'min_child_weight': 3,
                'colsample_bytree': 1.0, 'colsample_bylevel': 0.0, 'subsample': 0.8421052631578947, 'reg_lambda': 0.30000000000000004,
                'reg_alpha': 0.20833333333333334, 'seed': 33}

# Train model
model = XGBClassifier(**params)
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss", eval_set=eval_set, verbose=False)

# Create SHAP explainer
explainer = shap.Explainer(model)
shap_values = explainer(X)

# File paths
output_dir = '/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/4.SHAP可视化/'
titles = [
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-Heatmap Plot",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Bar Plot",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Bar Plot(Absolute Maximum Values)",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Beeswarm Plot",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Beeswarm Plot",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Bar Plot(Clustering)",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Bar Plot(Clustering-cutoff=0.8)",
    "Feature Importance by SHAP Values for Metastasis and Non-Metastasis of LN.epRLN-SHAP Bar Plot(Clustering-cutoff=1.8)"
]
filenames = [
    "Figure5-a9-LN.epRLN-heatmap_300dpi.tiff",
    "Figure5-a10-LN.epRLN-bar_plot_300dpi.tiff",
    "Figure5-a11-LN.epRLN-bar_plot_abs_max_300dpi.tiff",
    "Figure5-a12-LN.epRLN-beeswarm_300dpi.tiff",
    "Figure5-a13-LN.epRLN-beeswarm_red_300dpi.tiff",
    "Figure5-a14-LN.epRLN-bar_plot_clustering_300dpi.tiff",
    "Figure5-a15-LN.epRLN-bar_plot_clustering_cutoff_0.8_300dpi.tiff",
    "Figure5-a16-LN.epRLN-bar_plot_clustering_cutoff_1.8_300dpi.tiff"
]

# Plot and save each figure
plt.figure(figsize=(12, 8))

# Figure 1 - Heatmap
shap.plots.heatmap(shap_values[:1954], show=False)
plt.title(titles[0], fontsize=12, pad=20)  # 调整 pad 参数来增加标题与图像的间距
plt.savefig(output_dir + filenames[0], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 2 - Bar plot
shap.plots.bar(shap_values, show=False)
plt.title(titles[1], fontsize=12)
plt.savefig(output_dir + filenames[1], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 3 - Bar plot (absolute max values)
shap.plots.bar(shap_values.abs.max(0), show=False)
plt.title(titles[2], fontsize=12)
plt.savefig(output_dir + filenames[2], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 4 - Beeswarm plot
shap.plots.beeswarm(shap_values, show=False)
plt.title(titles[3], fontsize=12)
plt.savefig(output_dir + filenames[3], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 5 - Beeswarm plot with red gradient
shap.plots.beeswarm(shap_values.abs, color="shap_red", show=False)
plt.title(titles[4], fontsize=12)
plt.savefig(output_dir + filenames[4], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 6 - Bar plot with clustering
clustering = shap.utils.hclust(X, y)
shap.plots.bar(shap_values, clustering=clustering, show=False)
plt.title(titles[5], fontsize=12)
plt.savefig(output_dir + filenames[5], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 7 - Bar plot with clustering (cutoff=0.8)
shap.plots.bar(shap_values, clustering=clustering, clustering_cutoff=0.8, show=False)
plt.title(titles[6], fontsize=12)
plt.savefig(output_dir + filenames[6], format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Figure 8 - Bar plot with clustering (cutoff=1.8)
shap.plots.bar(shap_values, clustering=clustering, clustering_cutoff=1.8, show=False)
plt.title(titles[7], fontsize=12)
plt.savefig(output_dir + filenames[7], format='tiff', dpi=300, bbox_inches='tight')
plt.show()


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import shap
import matplotlib.colors as mcolors

# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {'eta': 0.027825594022071243, 'n_estimators': 34, 'gamma': 0.001, 'max_depth': 5, 'min_child_weight': 3,
                'colsample_bytree': 1.0, 'colsample_bylevel': 0.0, 'subsample': 0.8421052631578947, 'reg_lambda': 0.30000000000000004,
                'reg_alpha': 0.20833333333333334, 'seed': 33}

model = XGBClassifier(**params)
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss", eval_set=eval_set, verbose=False)

# Calculate SHAP values
explainer = shap.Explainer(model)
shap_values = explainer(X)

# Calculate mean absolute SHAP values for each feature
mean_abs_shap_values = np.mean(np.abs(shap_values.values), axis=0)
feature_names = X.columns

# Create a DataFrame for the feature importances
shap_importance_df = pd.DataFrame({'Feature': feature_names, 'Mean Abs SHAP': mean_abs_shap_values})

# Calculate contribution percentage
shap_importance_df['Contribution (%)'] = (shap_importance_df['Mean Abs SHAP'] / shap_importance_df['Mean Abs SHAP'].sum()) * 100

# Sort the DataFrame by contribution percentage (without changing the feature order)
shap_importance_df = shap_importance_df.sort_values(by='Contribution (%)', ascending=False)

# Create a color gradient from deep red to light red
cmap = mcolors.LinearSegmentedColormap.from_list("reds", ["red", "blue"])

# Normalize the rank (not the values) for color mapping
ranks = np.arange(len(shap_importance_df))  # ranking from top to bottom based on the feature order
norm = plt.Normalize(ranks.min(), ranks.max())
colors = cmap(norm(ranks))

# Plot the feature contributions as a bar chart
plt.figure(figsize=(12, 8))
bars = plt.barh(shap_importance_df['Feature'], shap_importance_df['Contribution (%)'], color=colors)
plt.xlabel('Contribution (%)')
plt.ylabel('Feature')
plt.title('Bar Plot of Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')
plt.gca().invert_yaxis()

# Add both SHAP mean and percentage values at the end of each bar
for bar, value, shap_value in zip(bars, shap_importance_df['Contribution (%)'], shap_importance_df['Mean Abs SHAP']):
    plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, f'{shap_value:.3f} ({value:.3f}%)', va='center')

# Save the full plot as a TIFF image with 300 dpi
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/Figure6-a1-LN.epRLN-bar-plot.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# 1. 挑选前十个 SHAP 贡献值最大的特征
top_10_features = shap_importance_df.head(10).copy()

# 2. 重新计算前十个特征的贡献百分比
top_10_features['Contribution (%)'] = (top_10_features['Mean Abs SHAP'] / top_10_features['Mean Abs SHAP'].sum()) * 100

# 3. 创建颜色渐变（从深红到浅红）
cmap_top_10 = mcolors.LinearSegmentedColormap.from_list("reds", ["red", "blue"])

# 排序新的前十个特征变量以进行颜色映射
ranks_top_10 = np.arange(len(top_10_features))
norm_top_10 = plt.Normalize(ranks_top_10.min(), ranks_top_10.max())
colors_top_10 = cmap_top_10(norm_top_10(ranks_top_10))  # 使用norm_top_10的__call__方法

# 4. 绘制前十个特征的贡献条形图
plt.figure(figsize=(12, 8))
bars_top_10 = plt.barh(top_10_features['Feature'], top_10_features['Contribution (%)'], color=colors_top_10)
plt.xlabel('Contribution (%)')
plt.ylabel('Feature')
plt.title('Top 10 Feature Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')
plt.gca().invert_yaxis()

# 5. 在每个条形图后添加 SHAP 平均值和百分比
for bar, value, shap_value in zip(bars_top_10, top_10_features['Contribution (%)'], top_10_features['Mean Abs SHAP']):
    plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, f'{shap_value:.3f} ({value:.3f}%)', va='center')


# Save the top 10 plot as a TIFF image with 300 dpi
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a1.1-LN.epRLN-top10-bar-plot.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import shap

# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {'eta': 0.027825594022071243, 'n_estimators': 34, 'gamma': 0.001, 'max_depth': 5, 'min_child_weight': 3,
                'colsample_bytree': 1.0, 'colsample_bylevel': 0.0, 'subsample': 0.8421052631578947, 'reg_lambda': 0.30000000000000004,
                'reg_alpha': 0.20833333333333334, 'seed': 33}

# 训练模型
model = XGBClassifier(**params)
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss", eval_set=eval_set, verbose=False)

# 计算SHAP值
explainer = shap.Explainer(model)
shap_values = explainer(X)

# 计算每个特征的平均绝对SHAP值
mean_abs_shap_values = np.mean(np.abs(shap_values.values), axis=0)
feature_names = X.columns

# 创建DataFrame存储特征重要性
shap_importance_df = pd.DataFrame({'Feature': feature_names, 'Mean Abs SHAP': mean_abs_shap_values})

# 计算贡献百分比
shap_importance_df['Contribution (%)'] = (shap_importance_df['Mean Abs SHAP'] / shap_importance_df['Mean Abs SHAP'].sum()) * 100

# 按照贡献百分比排序
shap_importance_df = shap_importance_df.sort_values(by='Contribution (%)', ascending=False)

# 颜色映射：深红到浅红渐变
cmap = mcolors.LinearSegmentedColormap.from_list("reds", ["blue", "red",])

# 对贡献百分比进行归一化，生成颜色
norm = plt.Normalize(vmin=shap_importance_df['Contribution (%)'].min(), vmax=shap_importance_df['Contribution (%)'].max())
colors = cmap(norm(shap_importance_df['Contribution (%)']))

# 绘制泡泡图
plt.figure(figsize=(12, 8))

# 泡泡大小根据SHAP值调整
bubble_sizes = shap_importance_df['Mean Abs SHAP'] * 5000  

# 添加网格线
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

# 绘制泡泡图，确保泡泡大小和SHAP值匹配，并反转Y轴
plt.scatter(shap_importance_df['Contribution (%)'], shap_importance_df['Feature'], 
            s=bubble_sizes, c=colors, alpha=0.8, edgecolors="w", linewidth=2)

plt.xlabel('Contribution (%)')
plt.ylabel('Feature')
plt.title('Bubble Chart of Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')

# 反转Y轴，使得泡泡大的在上面
plt.gca().invert_yaxis()

# 在每个泡泡旁添加SHAP值和贡献百分比，确保位置正确
for i, (shap_value, contribution) in enumerate(zip(shap_importance_df['Mean Abs SHAP'], shap_importance_df['Contribution (%)'])):
    plt.text(contribution + 0.5, i, f'{shap_value:.3f} ({contribution:.3f}%)', va='center', fontsize=10)

# 保存全样本泡泡图
#plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a2-LN.epRLN-bubble-plot.tiff', format='tiff', dpi=300, bbox_inches='tight')
#plt.show()


# 选取前十个特征
top_10_df = shap_importance_df.head(10).copy()

# 重新计算前十个特征的贡献百分比
top_10_df['Contribution (%)'] = (top_10_df['Mean Abs SHAP'] / top_10_df['Mean Abs SHAP'].sum()) * 100

# 生成Top 10的颜色映射
ranks_top10 = np.arange(len(top_10_df))
norm_top10 = plt.Normalize(ranks_top10.min(), ranks_top10.max())
colors_top10 = cmap(norm_top10(ranks_top10))

# 泡泡大小根据SHAP值调整
bubble_sizes_top10 = top_10_df['Mean Abs SHAP'] * 4000  

# 绘制Top 10泡泡图
plt.figure(figsize=(12, 8))

# 添加网格线
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

# 绘制Top 10泡泡图，确保Y轴反转
plt.scatter(top_10_df['Contribution (%)'], top_10_df['Feature'], 
            s=bubble_sizes_top10, c=colors_top10, alpha=0.8, edgecolors="w", linewidth=2)

plt.xlabel('Contribution (%)')
plt.ylabel('Feature')
plt.title('Top 10 Bubble Chart of SHAP Values and Contribution Percentages')

# 反转Y轴，使得泡泡大的在上面
plt.gca().invert_yaxis()

# 为每个泡泡添加SHAP值和贡献度百分比
for i, (shap_value, contribution) in enumerate(zip(top_10_df['Mean Abs SHAP'], top_10_df['Contribution (%)'])):
    plt.text(contribution + 0.5, i, f'{shap_value:.3f} ({contribution:.3f}%)', va='center', fontsize=10)

# 保存Top 10泡泡图
#plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a2.2-LN.epRLN-top10-bubble-plot2.tiff', 
     #       format='tiff', dpi=300, bbox_inches='tight')
#plt.show()


# %%
import matplotlib.pyplot as plt
import numpy as np

# Sort shap_importance_df by 'Contribution (%)' in descending order
shap_importance_df_sorted = shap_importance_df.sort_values(by='Contribution (%)', ascending=False).reset_index(drop=True)

# Prepare data for pie chart
labels = shap_importance_df_sorted['Feature']
sizes = shap_importance_df_sorted['Contribution (%)']

# Reverse color mapping to match the contribution order (largest = darkest)
colors = cmap(np.linspace(1, 0, len(sizes)))  # Reverse the order of color mapping

# Plot pie chart
plt.figure(figsize=(8, 8))
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140, counterclock=False,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})

plt.title('Pie Chart of Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')

# Save the pie chart as a TIFF image with 300 dpi
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a3-LN.epRLN-pie-chart.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Top 10 pie chart
top_10_df_sorted = shap_importance_df_sorted.head(10)

# Prepare data for top 10 pie chart
labels_top10 = top_10_df_sorted['Feature']
sizes_top10 = top_10_df_sorted['Contribution (%)']

# Reverse color mapping for top 10
colors_top10 = cmap(np.linspace(1, 0, len(sizes_top10)))  # Ensure largest contribution has the darkest color

# Plot pie chart for top 10
plt.figure(figsize=(8, 8))
plt.pie(sizes_top10, labels=labels_top10, colors=colors_top10, autopct='%1.1f%%', startangle=140, counterclock=False,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})

plt.title('Top 10 Pie Chart of Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')

# Save the top 10 pie chart as a TIFF image with 300 dpi
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a3.2-LN.epRLN-top10-pie-chart.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()


# %%
import matplotlib.pyplot as plt
import numpy as np

# Sort shap_importance_df by 'Contribution (%)' in descending order
shap_importance_df_sorted = shap_importance_df.sort_values(by='Contribution (%)', ascending=False).reset_index(drop=True)

# Prepare data for donut chart (环图)
labels = shap_importance_df_sorted['Feature']
sizes = shap_importance_df_sorted['Contribution (%)']

# Reverse color mapping to match the contribution order (largest = darkest)
colors = cmap(np.linspace(1, 0, len(sizes)))  # Reverse the order of color mapping

# Plot donut chart (环图)
plt.figure(figsize=(8, 8))
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140, counterclock=False,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})

# Add a white circle at the center to make it a donut chart
centre_circle = plt.Circle((0, 0), 0.70, fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

plt.title('Donut Chart of Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')

# Save the donut chart as a TIFF image with 300 dpi
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a4-LN.epRLN-donut-chart.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Top 10 donut chart (环图)
top_10_df_sorted = shap_importance_df_sorted.head(10)

# Prepare data for top 10 donut chart
labels_top10 = top_10_df_sorted['Feature']
sizes_top10 = top_10_df_sorted['Contribution (%)']

# Reverse color mapping for top 10
colors_top10 = cmap(np.linspace(1, 0, len(sizes_top10)))  # Ensure largest contribution has the darkest color

# Plot donut chart for top 10
plt.figure(figsize=(8, 8))
plt.pie(sizes_top10, labels=labels_top10, colors=colors_top10, autopct='%1.1f%%', startangle=140, counterclock=False,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})

# Add a white circle at the center to make it a donut chart
centre_circle_top10 = plt.Circle((0, 0), 0.70, fc='white')
fig_top10 = plt.gcf()
fig_top10.gca().add_artist(centre_circle_top10)

plt.title('Top 10 Donut Chart of Importances and Contributions Percentage based on SHAP values for Metastasis of LN.epRLN Random Forest Model')

# Save the top 10 donut chart as a TIFF image with 300 dpi
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a4.2-LN.epRLN-top10-donut-chart.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import shap
import matplotlib.colors as mcolors

# Load data
df = pd.read_csv('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/1.SJ/0.SHAP.csv')

# Select features and target variable
X = df[['Calcification','Mulifocality','Con-Paratracheal LNMR','LNM-prRLN','TCLNM',
                     'age','Size','Pretracheal LNMR','Pretracheal NLNM',
                     'Paratracheal LNMR','Paratracheal NLNM','TCLNMR','TCNLNM']]
y = df['LNM-epRLN']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=33)

# Define XGBClassifier parameters
params = {'eta': 0.027825594022071243, 'n_estimators': 34, 'gamma': 0.001, 'max_depth': 5, 'min_child_weight': 3,
                'colsample_bytree': 1.0, 'colsample_bylevel': 0.0, 'subsample': 0.8421052631578947, 'reg_lambda': 0.30000000000000004,
                'reg_alpha': 0.20833333333333334, 'seed': 33}

model = XGBClassifier(**params)
eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, early_stopping_rounds=10, eval_metric="logloss", eval_set=eval_set, verbose=False)

# Calculate SHAP values
explainer = shap.Explainer(model)
shap_values = explainer(X)

# Calculate mean absolute SHAP values for each feature
mean_abs_shap_values = np.mean(np.abs(shap_values.values), axis=0)
feature_names = X.columns

# Create a DataFrame for the feature importances
shap_importance_df = pd.DataFrame({'Feature': feature_names, 'Mean Abs SHAP': mean_abs_shap_values})

# Calculate contribution percentage
shap_importance_df['Contribution (%)'] = (shap_importance_df['Mean Abs SHAP'] / shap_importance_df['Mean Abs SHAP'].sum()) * 100

# Sort the DataFrame by contribution percentage
shap_importance_df = shap_importance_df.sort_values(by='Contribution (%)', ascending=False).reset_index(drop=True)

# Ensure DataFrame has no missing values
X_train_df = pd.DataFrame(X_train, columns=feature_names).fillna(0)

# Sort columns in X_train based on SHAP importance
X_train_sorted = X_train_df[shap_importance_df['Feature']]

# Plot heatmap of all features based on SHAP importance order
plt.figure(figsize=(12, 8))
sns.heatmap(X_train_sorted.corr(), annot=True, cmap='coolwarm', linewidths=0.5, center=0)
plt.title('Metastasis of LN.epRLN Heatmap of All Features (Sorted by SHAP Importance)')
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a5-SHAP-heatmap-all.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()

# Plot heatmap of top 10 features
top_10_features = shap_importance_df['Feature'].head(10)
X_train_top10_sorted = X_train_df[top_10_features]

plt.figure(figsize=(12, 8))
sns.heatmap(X_train_top10_sorted.corr(), annot=True, cmap='coolwarm', linewidths=0.5, center=0)
plt.title('Metastasis of LN.epRLN Heatmap of Top 10 Features (Sorted by SHAP Importance)')
plt.savefig('/Users/zj/Desktop/3.喉返神经入喉处淋巴结转移/0.结果/5.比例/figure6-a5-SHAP-heatmap-top10.tiff', format='tiff', dpi=300, bbox_inches='tight')
plt.show()



