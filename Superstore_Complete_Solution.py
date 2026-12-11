
# Required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

sns.set_theme(style='whitegrid')
plt.rcParams['figure.figsize'] = (10, 5)

# Dataset load — Superstore.csv ko notebook ke same folder mein rakhein
df = pd.read_csv('Superstore.csv')
df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce')

# Duplicate records remove; loss records bilkul preserve
df = df.drop_duplicates().copy()

# Common order/product/customer summaries
order_sales = df.groupby('Order ID').agg(Sales=('Sales','sum'), Profit=('Profit','sum'), Items=('Product ID','count'))

def show(q, value):
    print(f'Q{q} Output:')
    display(value)

def product_summary():
    x = df.groupby('Product Name').agg(Sales=('Sales','sum'), Profit=('Profit','sum'), Quantity=('Quantity','sum'))
    x['Profit Margin %'] = x['Profit'] / x['Sales'] * 100
    return x

def customer_summary():
    x = df.groupby(['Customer ID','Customer Name']).agg(Sales=('Sales','sum'), Profit=('Profit','sum'), Orders=('Order ID','nunique'))
    x['Profit Margin'] = x['Profit'] / x['Sales'] * 100
    x['AOV'] = x['Sales'] / x['Orders']
    return x

def plot_bar(series, title, horizontal=False):
    ax = series.plot(kind='barh' if horizontal else 'bar')
    ax.set_title(title); ax.set_ylabel('Value'); plt.tight_layout(); plt.show()

def plot_group_bar(frame, title):
    frame.plot(kind='bar'); plt.title(title); plt.ylabel('Amount'); plt.xticks(rotation=0); plt.tight_layout(); plt.show()

def plot_line(series, title):
    series.plot(kind='line', marker='o'); plt.title(title); plt.ylabel('Amount'); plt.tight_layout(); plt.show()

def plot_hist(series, title, xlabel):
    plt.hist(series.dropna(), bins=30); plt.title(title); plt.xlabel(xlabel); plt.tight_layout(); plt.show()

def plot_scatter(x, y, title, xlabel, ylabel):
    plt.scatter(x, y, alpha=.5); plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel); plt.tight_layout(); plt.show()

def plot_pie(series, title):
    series.plot(kind='pie', autopct='%1.1f%%'); plt.title(title); plt.ylabel(''); plt.tight_layout(); plt.show()

def plot_heatmap(frame, title):
    plt.figure(figsize=(11,6)); sns.heatmap(frame, annot=True, fmt='.0f', cmap='YlGnBu'); plt.title(title); plt.tight_layout(); plt.show()

print('Dataset shape:', df.shape)
print('Dataset ready. Rows with negative profit:', (df['Profit'] < 0).sum())


# ## Section 1 — Data Understanding and Exploration


# ### Q1. Python source code or Jupyter Notebook.


print('Dataset loaded:', df.shape)


# ### Q2. Data cleaning and preprocessing steps.


display(df.head(10)); display(df.tail(10))


# ### Q3. Pandas operations used for analysis.


print('Rows:', len(df), '| Columns:', df.shape[1])


# ### Q4. At least 10 meaningful visualizations.


print(df.columns.tolist())


# ### Q5. At least 15 analytical findings.


display(df.dtypes.to_frame('Data Type'))


# ### Q6. Five business recommendations based on the findings.


print('Numerical:', df.select_dtypes(include=np.number).columns.tolist()); print('Categorical:', df.select_dtypes(exclude=np.number).columns.tolist())


# ### Q7. A final conclusion explaining the overall business performance.


display(df.isna().sum().to_frame('Missing Values'))


# ### Q8. Calculate the percentage of missing values in each column.


display((df.isna().mean()*100).round(2).to_frame('Missing %'))


# ### Q9. Check whether the dataset contains duplicate records.


print('Duplicate rows:', df.duplicated().sum())


# ### Q10. Identify and remove duplicate records.


df.drop_duplicates(inplace=True); print('After removing duplicates:', df.shape)


# ### Q11. Generate descriptive statistics for all numerical columns.


display(df.describe(include='number').T)


# ### Q12. Calculate the number of unique customers.


print('Unique customers:', df['Customer ID'].nunique())


# ### Q13. Calculate the number of unique orders.


print('Unique orders:', df['Order ID'].nunique())


# ### Q14. Calculate the number of unique products.


print('Unique products:', df['Product ID'].nunique())


# ### Q15. Count the number of unique cities, states and countries.


print({c: df[c].nunique() for c in ['City','State','Country']})


# ### Q16. Identify all unique product categories.


print(df['Category'].dropna().unique().tolist())


# ### Q17. Identify all unique product sub-categories.


print(sorted(df['Sub-Category'].dropna().unique().tolist()))


# ### Q18. Calculate the number of records belonging to each Segment.


display(df['Segment'].value_counts().to_frame('Records'))


# ### Q19. Identify the earliest and latest order dates.


print('Earliest:', df['Order Date'].min(), '| Latest:', df['Order Date'].max())


# ### Q20. Identify the earliest and latest shipping dates.


print('Earliest:', df['Ship Date'].min(), '| Latest:', df['Ship Date'].max())


# ## Section 2 — Sales Analysis


# ### Q21. Calculate the total sales generated by the company.


show(21, df['Sales'].sum())


# ### Q22. Calculate the average sales per transaction row.


show(22, df['Sales'].mean())


# ### Q23. Calculate the minimum and maximum sales.


show(23, df['Sales'].agg(['min','max']))


# ### Q24. Identify the top 10 transactions with the highest sales.


display(df.nlargest(10,'Sales')[['Order ID','Product Name','Sales','Profit']])


# ### Q25. Identify the bottom 10 transactions with the lowest sales.


display(df.nsmallest(10,'Sales')[['Order ID','Product Name','Sales','Profit']])


# ### Q26. Calculate total sales by customer segment.


show(26, df.groupby('Segment')['Sales'].sum().sort_values(ascending=False))


# ### Q27. Identify the segment generating the highest sales.


show(27, df.groupby('Segment')['Sales'].sum().idxmax())


# ### Q28. Calculate total sales by region.


show(28, df.groupby('Region')['Sales'].sum().sort_values(ascending=False))


# ### Q29. Identify the region contributing the highest percentage of sales.


region_sales=df.groupby('Region')['Sales'].sum(); show(29, (region_sales/df['Sales'].sum()*100).sort_values(ascending=False))


# ### Q30. Calculate total sales by state.


show(30, df.groupby('State')['Sales'].sum().sort_values(ascending=False))


# ### Q31. Identify the top 10 states based on sales.


display(df.groupby('State')['Sales'].sum().nlargest(10))


# ### Q32. Identify the bottom 10 states based on sales.


display(df.groupby('State')['Sales'].sum().nsmallest(10))


# ### Q33. Calculate total sales by city.


show(33, df.groupby('City')['Sales'].sum().sort_values(ascending=False))


# ### Q34. Identify the top 10 cities generating the highest sales.


display(df.groupby('City')['Sales'].sum().nlargest(10))


# ### Q35. Calculate total sales by shipping mode.


show(35, df.groupby('Ship Mode')['Sales'].sum().sort_values(ascending=False))


# ### Q36. Calculate the percentage contribution of each shipping mode to overall sales.


show(36, df.groupby('Ship Mode')['Sales'].sum().pipe(lambda x: x/x.sum()*100))


# ### Q37. Calculate the average sales per order.


show(37, order_sales['Sales'].mean())


# ### Q38. Calculate the average sales per customer.


show(38, df.groupby('Customer ID')['Sales'].sum().mean())


# ### Q39. Calculate total sales by country.


show(39, df.groupby('Country')['Sales'].sum().sort_values(ascending=False))


# ### Q40. Visualize sales distribution using an appropriate chart.


plot_hist(df['Sales'], 'Sales distribution', 'Sales')


# ## Section 3 — Profitability Analysis


# ### Q41. Calculate the total profit generated by the company.


show(41, df['Profit'].sum())


# ### Q42. Calculate average profit per transaction row.


show(42, df['Profit'].mean())


# ### Q43. Identify the transaction with the highest profit.


display(df.loc[[df['Profit'].idxmax()], ['Order ID','Product Name','Sales','Profit']])


# ### Q44. Identify the transaction with the lowest profit.


display(df.loc[[df['Profit'].idxmin()], ['Order ID','Product Name','Sales','Profit']])


# ### Q45. Identify the top 10 most profitable transactions.


display(df.nlargest(10,'Profit')[['Order ID','Product Name','Sales','Profit']])


# ### Q46. Identify the 10 transactions generating the highest losses.


display(df.nsmallest(10,'Profit')[['Order ID','Product Name','Sales','Profit']])


# ### Q47. Calculate total profit by region.


show(47, df.groupby('Region')['Profit'].sum().sort_values(ascending=False))


# ### Q48. Identify the most profitable region.


show(48, df.groupby('Region')['Profit'].sum().idxmax())


# ### Q49. Identify the least profitable region.


show(49, df.groupby('Region')['Profit'].sum().idxmin())


# ### Q50. Calculate total profit by state.


show(50, df.groupby('State')['Profit'].sum().sort_values(ascending=False))


# ### Q51. Identify the top 10 most profitable states.


display(df.groupby('State')['Profit'].sum().nlargest(10))


# ### Q52. Identify the bottom 10 states based on profit.


display(df.groupby('State')['Profit'].sum().nsmallest(10))


# ### Q53. Calculate total profit by city.


show(53, df.groupby('City')['Profit'].sum().sort_values(ascending=False))


# ### Q54. Identify cities where the company is operating at a loss.


display(df.groupby('City')['Profit'].sum().loc[lambda x:x<0].sort_values())


# ### Q55. Calculate profit by customer segment.


show(55, df.groupby('Segment')['Profit'].sum().sort_values(ascending=False))


# ### Q56. Identify the most profitable customer segment.


show(56, df.groupby('Segment')['Profit'].sum().idxmax())


# ### Q57. Calculate profit by shipping mode.


show(57, df.groupby('Ship Mode')['Profit'].sum().sort_values(ascending=False))


# ### Q58. Calculate the company's overall profit margin.


show(58, df['Profit'].sum()/df['Sales'].sum()*100)


# ### Q59. Calculate profit margin for each transaction.


df['Profit Margin %']=df['Profit']/df['Sales']*100; display(df[['Order ID','Sales','Profit','Profit Margin %']].head(10))


# ### Q60. Identify transactions with negative profit margins.


display(df.loc[df['Profit Margin %']<0, ['Order ID','Product Name','Sales','Profit','Profit Margin %']].head(20))


# ## Section 4 — Product-Wise Sales and Profit Analysis


# ### Q61. Calculate total sales for each individual product.


show(61, df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False))


# ### Q62. Calculate total profit for each individual product.


show(62, df.groupby('Product Name')['Profit'].sum().sort_values(ascending=False))


# ### Q63. Calculate total quantity sold for each product.


show(63, df.groupby('Product Name')['Quantity'].sum().sort_values(ascending=False))


# ### Q64. Identify the top 10 products by total sales.


display(df.groupby('Product Name')['Sales'].sum().nlargest(10))


# ### Q65. Identify the bottom 10 products by total sales.


display(df.groupby('Product Name')['Sales'].sum().nsmallest(10))


# ### Q66. Identify the top 10 products by total profit.


display(df.groupby('Product Name')['Profit'].sum().nlargest(10))


# ### Q67. Identify the bottom 10 products by total profit.


display(df.groupby('Product Name')['Profit'].sum().nsmallest(10))


# ### Q68. Identify products generating negative total profit.


display(df.groupby('Product Name')['Profit'].sum().loc[lambda x:x<0].sort_values())


# ### Q69. Identify products with high sales but low profit.


prod_summary=product_summary(); display(prod_summary.sort_values('Sales',ascending=False).head(20).query('`Profit Margin %` < 5'))


# ### Q70. Identify products with low sales but high profit.


display(prod_summary.sort_values('Profit Margin %',ascending=False).head(20).loc[lambda x: x['Sales'] < prod_summary['Sales'].median()])


# ### Q71. Calculate the average selling value per unit for each product.


show(71, (df.groupby('Product Name')['Sales'].sum()/df.groupby('Product Name')['Quantity'].sum()).sort_values(ascending=False))


# ### Q72. Calculate profit per unit sold for each product.


show(72, (df.groupby('Product Name')['Profit'].sum()/df.groupby('Product Name')['Quantity'].sum()).sort_values())


# ### Q73. Identify the most frequently purchased products.


show(73, df.groupby('Product Name')['Order ID'].nunique().sort_values(ascending=False))


# ### Q74. Identify products that have never generated a positive profit.


display(df.groupby('Product Name')['Profit'].sum().loc[lambda x:x<=0].sort_values())


# ### Q75. Compare product sales and profit using a scatter plot.


plot_scatter(prod_summary['Sales'],prod_summary['Profit'],'Product Sales vs Profit','Total Sales','Total Profit')


# ### Q76. Find products that contribute to the top 20% of total sales.


cum=prod_summary['Sales'].sort_values(ascending=False).cumsum()/df['Sales'].sum(); display(cum[cum<=0.20].to_frame('Cumulative Sales Share'))


# ### Q77. Calculate the percentage contribution of each product to overall sales.


show(77, df.groupby('Product Name')['Sales'].sum().pipe(lambda x:x/x.sum()*100).sort_values(ascending=False))


# ### Q78. Calculate the percentage contribution of each product to overall profit.


show(78, df.groupby('Product Name')['Profit'].sum().pipe(lambda x:x/df['Profit'].sum()*100).sort_values(ascending=False))


# ### Q79. Rank all products based on sales.


show(79, df.groupby('Product Name')['Sales'].sum().rank(ascending=False,method='min').sort_values().head(20))


# ### Q80. Rank all products based on profitability.


show(80, df.groupby('Product Name')['Profit'].sum().rank(ascending=False,method='min').sort_values().head(20))


# ## Section 5 — Category and Sub-Category Analysis


# ### Q81. Calculate total sales for each product category.


show(81, df.groupby('Category')['Sales'].sum())


# ### Q82. Calculate total profit for each product category.


show(82, df.groupby('Category')['Profit'].sum())


# ### Q83. Calculate total quantity sold for each category.


show(83, df.groupby('Category')['Quantity'].sum())


# ### Q84. Calculate average sales for each category.


show(84, df.groupby('Category')['Sales'].mean())


# ### Q85. Calculate profit margin for each category.


show(85, df.groupby('Category').apply(lambda x:x['Profit'].sum()/x['Sales'].sum()*100, include_groups=False))


# ### Q86. Identify the category generating the highest sales.


show(86, df.groupby('Category')['Sales'].sum().idxmax())


# ### Q87. Identify the category generating the highest profit.


show(87, df.groupby('Category')['Profit'].sum().idxmax())


# ### Q88. Identify the category with the lowest profit margin.


show(88, (df.groupby('Category')['Profit'].sum()/df.groupby('Category')['Sales'].sum()*100).idxmin())


# ### Q89. Calculate sales for each sub-category.


show(89, df.groupby('Sub-Category')['Sales'].sum().sort_values(ascending=False))


# ### Q90. Calculate profit for each sub-category.


show(90, df.groupby('Sub-Category')['Profit'].sum().sort_values(ascending=False))


# ### Q91. Identify the top five sub-categories by sales.


display(df.groupby('Sub-Category')['Sales'].sum().nlargest(5))


# ### Q92. Identify the top five sub-categories by profit.


display(df.groupby('Sub-Category')['Profit'].sum().nlargest(5))


# ### Q93. Identify the bottom five sub-categories by profit.


display(df.groupby('Sub-Category')['Profit'].sum().nsmallest(5))


# ### Q94. Identify sub-categories generating negative profits.


display(df.groupby('Sub-Category')['Profit'].sum().loc[lambda x:x<0])


# ### Q95. Compare Furniture, Office Supplies and Technology in terms of sales and profit.


display(df.groupby('Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Quantity=('Quantity','sum'))) 


# ### Q96. Create a category-wise sales and profit comparison chart.


plot_group_bar(df.groupby('Category')[['Sales','Profit']].sum(),'Category sales and profit')


# ### Q97. Create a sub-category-wise profitability chart.


plot_bar(df.groupby('Sub-Category')['Profit'].sum().sort_values(),'Profit by sub-category')


# ### Q98. Identify sub-categories with high sales but negative profit.


sub= df.groupby('Sub-Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum')); display(sub[(sub.Sales>sub.Sales.median())&(sub.Profit<0)])


# ### Q99. Calculate each sub-category's contribution to its parent category's sales.


sub_sales=df.groupby(['Category','Sub-Category'])['Sales'].sum(); cat_sales=df.groupby('Category')['Sales'].sum(); display((sub_sales/cat_sales.reindex(sub_sales.index.get_level_values(0)).values*100).rename('Category Sales %'))


# ### Q100. Determine which category should receive more business investment based on sales and profitability.


display(df.groupby('Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Profit_Margin=lambda x:x.Profit/x.Sales*100).sort_values('Profit_Margin',ascending=False)); print('Investment suggestion: prioritize categories with strong profit and positive margin, not sales alone.')


# ## Section 6 — Discount Analysis


# ### Q101. Calculate the total number of transactions where a discount was applied.


show(101, (df['Discount']>0).sum())


# ### Q102. Identify all unique discount percentages.


show(102, sorted(df['Discount'].dropna().unique().tolist()))


# ### Q103. Calculate the average discount offered by the company.


show(103, df['Discount'].mean()*100)


# ### Q104. Calculate total sales for each discount level.


show(104, df.groupby('Discount')['Sales'].sum())


# ### Q105. Calculate total profit for each discount level.


show(105, df.groupby('Discount')['Profit'].sum())


# ### Q106. Calculate average profit at each discount level.


show(106, df.groupby('Discount')['Profit'].mean())


# ### Q107. Compare profit margins for discounted and non-discounted transactions.


display(df.groupby(df['Discount']>0).agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Profit_Margin=lambda x:x.Profit/x.Sales*100).rename(index={False:'No discount',True:'Discount'}))


# ### Q108. Identify transactions where a discount resulted in negative profit.


display(df[(df.Discount>0)&(df.Profit<0)][['Order ID','Product Name','Discount','Sales','Profit']].head(30))


# ### Q109. Find products where higher discounts are associated with losses.


display(df.groupby('Product Name').apply(lambda x:pd.Series({'Avg Discount':x.Discount.mean(),'Total Profit':x.Profit.sum()}),include_groups=False).query('`Avg Discount` > 0.2 and `Total Profit` < 0').sort_values('Total Profit').head(20))


# ### Q110. Calculate the relationship between discount and profit.


show(110, df[['Discount','Profit']].corr().iloc[0,1])


# ### Q111. Create a scatter plot showing Discount versus Profit.


plot_scatter(df['Discount'],df['Profit'],'Discount vs Profit','Discount','Profit')


# ### Q112. Identify the discount percentage associated with the highest average profit.


show(112, df.groupby('Discount')['Profit'].mean().idxmax())


# ### Q113. Identify categories where discounts have the greatest negative impact on profit.


display(df.groupby('Category').apply(lambda x:pd.Series({'Discounted Profit':x.loc[x.Discount>0,'Profit'].sum(),'No Discount Profit':x.loc[x.Discount==0,'Profit'].sum()}),include_groups=False))


# ### Q114. Identify sub-categories where discounts are associated with increased sales but reduced profit.


display(df.groupby('Sub-Category').apply(lambda x:pd.Series({'Discounted Sales':x.loc[x.Discount>0,'Sales'].sum(),'Discounted Profit':x.loc[x.Discount>0,'Profit'].sum(),'No-discount Sales':x.loc[x.Discount==0,'Sales'].sum(),'No-discount Profit':x.loc[x.Discount==0,'Profit'].sum()}),include_groups=False).sort_values('Discounted Sales',ascending=False).head(20))


# ### Q115. Recommend an appropriate discount strategy based on the findings.


print('Strategy: cap discounts where average/total profit turns negative; test category-specific discounts and monitor margin, not sales alone.')


# ## Section 7 — Customer Analysis


# ### Q116. Calculate total sales generated by each customer.


show(116, df.groupby(['Customer ID','Customer Name'])['Sales'].sum().sort_values(ascending=False))


# ### Q117. Calculate total profit generated by each customer.


show(117, df.groupby(['Customer ID','Customer Name'])['Profit'].sum().sort_values(ascending=False))


# ### Q118. Calculate the total number of orders placed by each customer.


show(118, df.groupby('Customer ID')['Order ID'].nunique().sort_values(ascending=False))


# ### Q119. Identify the top 10 customers based on sales.


display(df.groupby('Customer Name')['Sales'].sum().nlargest(10))


# ### Q120. Identify the top 10 customers based on profit.


display(df.groupby('Customer Name')['Profit'].sum().nlargest(10))


# ### Q121. Identify the bottom 10 customers based on profit.


display(df.groupby('Customer Name')['Profit'].sum().nsmallest(10))


# ### Q122. Identify customers who generated losses for the company.


display(df.groupby('Customer Name')['Profit'].sum().loc[lambda x:x<0].sort_values())


# ### Q123. Calculate average order value for each customer.


cust_order=df.groupby(['Customer ID','Order ID'])['Sales'].sum(); display(cust_order.groupby('Customer ID').mean().sort_values(ascending=False).head(20))


# ### Q124. Identify customers with the highest average order value.


display(cust_order.groupby('Customer ID').mean().nlargest(10))


# ### Q125. Calculate the number of unique products purchased by each customer.


show(125, df.groupby('Customer ID')['Product ID'].nunique().sort_values(ascending=False))


# ### Q126. Identify customers purchasing products from multiple categories.


cats=df.groupby('Customer ID')['Category'].nunique(); show(126, cats[cats>1].sort_values(ascending=False))


# ### Q127. Calculate sales by customer segment.


show(127, df.groupby('Segment')['Sales'].sum())


# ### Q128. Calculate profit by customer segment.


show(128, df.groupby('Segment')['Profit'].sum())


# ### Q129. Compare Consumer, Corporate and Home Office segments.


display(df.groupby('Segment').agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Customers=('Customer ID','nunique'),Orders=('Order ID','nunique')).assign(AOV=lambda x:x.Sales/x.Orders))


# ### Q130. Identify which customer segment has the highest average order value.


show(130, (df.groupby('Segment')['Sales'].sum()/df.groupby('Segment')['Order ID'].nunique()).idxmax())


# ### Q131. Identify the most profitable customer segment.


show(131, df.groupby('Segment')['Profit'].sum().idxmax())


# ### Q132. Calculate each customer's contribution to overall sales.


show(132, df.groupby('Customer ID')['Sales'].sum().pipe(lambda x:x/x.sum()*100).sort_values(ascending=False))


# ### Q133. Rank customers based on their total sales.


show(133, df.groupby('Customer ID')['Sales'].sum().rank(ascending=False).sort_values().head(20))


# ### Q134. Perform customer segmentation using sales and profit.


cust=customer_summary(); cust['Sales Group']=pd.qcut(cust['Sales'].rank(method='first'),4,labels=['Low','Medium','High','Very High']); display(cust.groupby('Sales Group',observed=False)[['Sales','Profit']].mean())


# ### Q135. Identify customers who generate high sales but low profits.


display(customer_summary().sort_values('Sales',ascending=False).head(20).query('`Profit Margin` < 5'))


# ## Section 8 — Regional and Geographical Analysis


# ### Q136. Calculate total sales for each region.


show(136, df.groupby('Region')['Sales'].sum())


# ### Q137. Calculate total profit for each region.


show(137, df.groupby('Region')['Profit'].sum())


# ### Q138. Calculate profit margin for each region.


show(138, (df.groupby('Region')['Profit'].sum()/df.groupby('Region')['Sales'].sum()*100))


# ### Q139. Identify the region with the highest sales.


show(139, df.groupby('Region')['Sales'].sum().idxmax())


# ### Q140. Identify the region with the highest profit.


show(140, df.groupby('Region')['Profit'].sum().idxmax())


# ### Q141. Identify regions generating negative profits.


display(df.groupby('Region')['Profit'].sum().loc[lambda x:x<0])


# ### Q142. Calculate sales by state and region.


show(142, df.pivot_table(index=['Region','State'],values='Sales',aggfunc='sum'))


# ### Q143. Identify the top five cities in each region based on sales.


display(df.groupby('Region',group_keys=False).apply(lambda x:x.groupby('City')['Sales'].sum().nlargest(5),include_groups=False))


# ### Q144. Identify the top five cities in each region based on profit.


display(df.groupby('Region',group_keys=False).apply(lambda x:x.groupby('City')['Profit'].sum().nlargest(5),include_groups=False))


# ### Q145. Compare sales performance across states.


show(145, df.groupby('State')['Sales'].sum().sort_values(ascending=False))


# ### Q146. Identify states with high sales but low profit.


state= df.groupby('State').agg(Sales=('Sales','sum'),Profit=('Profit','sum')); display(state.sort_values('Sales',ascending=False).head(15).query('Profit < Profit.median()'))


# ### Q147. Identify states with low sales but high profit.


display(state.sort_values('Profit',ascending=False).tail(20).query('Sales < Sales.median()'))


# ### Q148. Calculate the number of unique customers in each region.


show(148, df.groupby('Region')['Customer ID'].nunique())


# ### Q149. Calculate average sales per customer in each region.


show(149, df.groupby('Region')['Sales'].sum()/df.groupby('Region')['Customer ID'].nunique())


# ### Q150. Determine which region should receive additional marketing investment.


display(df.groupby('Region').agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Customers=('Customer ID','nunique')).assign(Margin=lambda x:x.Profit/x.Sales*100).sort_values('Margin',ascending=False)); print('Marketing investment: choose regions with growth potential and healthy margins.')


# ## Section 9 — Time-Series Analysis


# ### Q151. Convert Order Date into a proper datetime format.


df['Order Date']=pd.to_datetime(df['Order Date']); print(df['Order Date'].dtype)


# ### Q152. Extract the year from Order Date.


df['Year']=df['Order Date'].dt.year; display(df[['Order Date','Year']].head())


# ### Q153. Extract the month from Order Date.


df['Month']=df['Order Date'].dt.month; display(df[['Order Date','Month']].head())


# ### Q154. Extract the month name from Order Date.


df['Month Name']=df['Order Date'].dt.month_name(); display(df[['Order Date','Month Name']].head())


# ### Q155. Extract the quarter from Order Date.


df['Quarter']=df['Order Date'].dt.to_period('Q'); display(df[['Order Date','Quarter']].head())


# ### Q156. Calculate total sales for each year.


show(156, df.groupby('Year')['Sales'].sum())


# ### Q157. Calculate total profit for each year.


show(157, df.groupby('Year')['Profit'].sum())


# ### Q158. Calculate monthly sales for the entire dataset.


show(158, df.set_index('Order Date')['Sales'].resample('MS').sum())


# ### Q159. Calculate monthly profit for the entire dataset.


show(159, df.set_index('Order Date')['Profit'].resample('MS').sum())


# ### Q160. Identify the month with the highest sales.


show(160, df.set_index('Order Date')['Sales'].resample('MS').sum().idxmax())


# ### Q161. Identify the month with the lowest sales.


show(161, df.set_index('Order Date')['Sales'].resample('MS').sum().idxmin())


# ### Q162. Identify the month with the highest profit.


show(162, df.set_index('Order Date')['Profit'].resample('MS').sum().idxmax())


# ### Q163. Compare annual sales performance.


plot_bar(df.groupby('Year')['Sales'].sum(),'Annual sales')


# ### Q164. Calculate year-over-year sales growth.


show(164, df.groupby('Year')['Sales'].sum().pct_change()*100)


# ### Q165. Calculate year-over-year profit growth.


show(165, df.groupby('Year')['Profit'].sum().pct_change()*100)


# ### Q166. Calculate quarterly sales for each year.


show(166, df.groupby([df['Order Date'].dt.year,df['Order Date'].dt.quarter])['Sales'].sum())


# ### Q167. Identify seasonal sales patterns.


display(df.groupby(df['Order Date'].dt.month_name())['Sales'].mean().reindex(['January','February','March','April','May','June','July','August','September','October','November','December']))


# ### Q168. Compare sales performance across different quarters.


show(168, df.groupby(df['Order Date'].dt.quarter)['Sales'].sum())


# ### Q169. Calculate a three-month moving average of sales.


show(169, df.set_index('Order Date')['Sales'].resample('MS').sum().rolling(3).mean())


# ### Q170. Calculate a three-month moving average of profit.


show(170, df.set_index('Order Date')['Profit'].resample('MS').sum().rolling(3).mean())


# ### Q171. Plot monthly sales trends using a line chart.


plot_line(df.set_index('Order Date')['Sales'].resample('MS').sum(),'Monthly sales trend')


# ### Q172. Plot monthly profit trends using a line chart.


plot_line(df.set_index('Order Date')['Profit'].resample('MS').sum(),'Monthly profit trend')


# ### Q173. Determine whether sales are increasing or decreasing over time.


trend=df.groupby('Year')['Sales'].sum(); print('Increasing' if trend.iloc[-1]>trend.iloc[0] else 'Decreasing', '| annual sales:', trend.to_dict())


# ### Q174. Identify months where sales increased but profit decreased.


monthly=df.set_index('Order Date')[['Sales','Profit']].resample('MS').sum(); display(monthly[(monthly.Sales.diff()>0)&(monthly.Profit.diff()<0)])


# ### Q175. Recommend business strategies based on seasonal trends.


print('Plan inventory and campaigns around high-sales months; prepare cash and margin controls during weak-profit months.')


# ## Section 10 — Order and Shipping Analysis


# ### Q176. Calculate the total number of unique orders.


show(176, df['Order ID'].nunique())


# ### Q177. Calculate the average number of products per order.


show(177, df.groupby('Order ID')['Product ID'].count().mean())


# ### Q178. Identify the largest order based on total sales.


display(order_sales.nlargest(1,'Sales'))


# ### Q179. Identify the smallest order based on total sales.


display(order_sales.nsmallest(1,'Sales'))


# ### Q180. Calculate total sales per order.


show(180, order_sales['Sales'].sort_values(ascending=False))


# ### Q181. Calculate total profit per order.


show(181, df.groupby('Order ID')['Profit'].sum().sort_values(ascending=False))


# ### Q182. Identify orders containing multiple product categories.


multi=df.groupby('Order ID')['Category'].nunique(); show(182, multi[multi>1])


# ### Q183. Identify the most frequently used shipping mode.


show(183, df['Ship Mode'].value_counts())


# ### Q184. Calculate total sales by shipping mode.


show(184, df.groupby('Ship Mode')['Sales'].sum())


# ### Q185. Calculate total profit by shipping mode.


show(185, df.groupby('Ship Mode')['Profit'].sum())


# ### Q186. Calculate the average shipping duration using Ship Date and Order Date.


df['Shipping Days']=(df['Ship Date']-df['Order Date']).dt.days; show(186, df['Shipping Days'].mean())


# ### Q187. Identify orders with the longest shipping duration.


display(df.nlargest(10,'Shipping Days')[['Order ID','Order Date','Ship Date','Shipping Days']])


# ### Q188. Identify orders with the shortest shipping duration.


display(df.nsmallest(10,'Shipping Days')[['Order ID','Order Date','Ship Date','Shipping Days']])


# ### Q189. Compare shipping duration across different shipping modes.


show(189, df.groupby('Ship Mode')['Shipping Days'].mean().sort_values())


# ### Q190. Determine whether shipping mode has any relationship with order profitability.


display(df.groupby('Ship Mode').agg(Orders=('Order ID','nunique'),Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Profit_per_Order=lambda x:x.Profit/x.Orders))


# ## Section 11 — Advanced Pandas Operations


# ### Q191. Use groupby() to calculate sales by category.


show(191, df.groupby('Category')['Sales'].sum())


# ### Q192. Use groupby() to calculate profit by region.


show(192, df.groupby('Region')['Profit'].sum())


# ### Q193. Use multiple columns in groupby() to calculate sales by Region and Category.


show(193, df.groupby(['Region','Category'])['Sales'].sum())


# ### Q194. Use pivot_table() to create a Region versus Category sales summary.


show(194, df.pivot_table(index='Region',columns='Category',values='Sales',aggfunc='sum'))


# ### Q195. Create a pivot table showing profit by Segment and Category.


show(195, df.pivot_table(index='Segment',columns='Category',values='Profit',aggfunc='sum'))


# ### Q196. Use crosstab() to count orders by Segment and Ship Mode.


show(196, pd.crosstab(df['Segment'],df['Ship Mode']))


# ### Q197. Use sort_values() to identify the top 20 products by sales.


show(197, df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False).head(20))


# ### Q198. Use nlargest() to find the top 10 customers by profit.


show(198, df.groupby('Customer Name')['Profit'].sum().nlargest(10))


# ### Q199. Use nsmallest() to find the 10 least profitable products.


show(199, df.groupby('Product Name')['Profit'].sum().nsmallest(10))


# ### Q200. Use apply() to calculate a custom profit classification.


df['Profit Class']=df['Profit'].apply(lambda p:'Loss' if p<0 else ('Low Profit' if p<50 else 'Profitable')); show(200,df['Profit Class'].value_counts())


# ### Q201. Use map() to convert numeric discount values into discount categories.


df['Discount Category']=df['Discount'].map(lambda d:'No discount' if d==0 else ('Low' if d<=0.2 else 'High')); show(201,df['Discount Category'].value_counts())


# ### Q202. Use cut() to divide sales into Low, Medium and High sales groups.


df['Sales Group']=pd.cut(df['Sales'],bins=[-np.inf,100,500,np.inf],labels=['Low','Medium','High']); show(202,df['Sales Group'].value_counts())


# ### Q203. Use qcut() to divide customers into four groups based on sales.


customer_summary()['Sales'].groupby(pd.qcut(customer_summary()['Sales'].rank(method='first'),4,labels=['Q1','Q2','Q3','Q4'])).agg(['min','max','count'])


# ### Q204. Use transform() to calculate each product's percentage contribution to its category's sales.


df['Category Sales %']=df['Sales']/df.groupby('Category')['Sales'].transform('sum')*100; display(df[['Category','Product Name','Sales','Category Sales %']].head(10))


# ### Q205. Use rank() to rank products within each category.


df['Product Rank in Category']=df.groupby('Category')['Sales'].rank(ascending=False,method='min'); display(df[['Category','Product Name','Sales','Product Rank in Category']].head(20))


# ### Q206. Use merge() to combine separate customer and sales summary DataFrames.


customers=df[['Customer ID','Customer Name','Segment']].drop_duplicates(); sales_summary=df.groupby('Customer ID',as_index=False)['Sales'].sum(); display(customers.merge(sales_summary,on='Customer ID').head(10))


# ### Q207. Use melt() to convert a wide-format sales summary into long format.


wide=df.pivot_table(index='Region',columns='Category',values='Sales',aggfunc='sum').reset_index(); display(wide.melt(id_vars='Region',var_name='Category',value_name='Sales').head(10))


# ### Q208. Use filter() to select products with sales greater than a specified threshold.


display(df.groupby('Product Name')['Sales'].sum().loc[lambda x:x>10000].sort_values(ascending=False))


# ### Q209. Use query() to identify transactions where Profit is negative and Discount is greater than 0.2.


display(df.query('Profit < 0 and Discount > 0.2')[['Order ID','Product Name','Discount','Sales','Profit']].head(30))


# ### Q210. Use resample() to calculate monthly sales after setting Order Date as the index.


monthly_sales=df.set_index('Order Date').resample('MS')['Sales'].sum(); show(210,monthly_sales)


# ## Section 12 — Data Visualization


# ### Q211. Create a bar chart showing total sales by category.


plot_bar(df.groupby('Category')['Sales'].sum(),'Sales by category')


# ### Q212. Create a bar chart showing total profit by category.


plot_bar(df.groupby('Category')['Profit'].sum(),'Profit by category')


# ### Q213. Create a pie chart showing category-wise sales contribution.


plot_pie(df.groupby('Category')['Sales'].sum(),'Category sales share')


# ### Q214. Create a horizontal bar chart showing the top 10 products by sales.


plot_bar(df.groupby('Product Name')['Sales'].sum().nlargest(10),'Top 10 products by sales',horizontal=True)


# ### Q215. Create a horizontal bar chart showing the top 10 products by profit.


plot_bar(df.groupby('Product Name')['Profit'].sum().nlargest(10),'Top 10 products by profit',horizontal=True)


# ### Q216. Create a bar chart comparing sales and profit across regions.


plot_group_bar(df.groupby('Region')[['Sales','Profit']].sum(),'Sales and profit by region')


# ### Q217. Create a line chart showing yearly sales trends.


plot_line(df.groupby('Year')['Sales'].sum(),'Yearly sales trend')


# ### Q218. Create a line chart showing monthly sales trends.


plot_line(df.set_index('Order Date')['Sales'].resample('MS').sum(),'Monthly sales trend')


# ### Q219. Create a heatmap showing sales by Region and Category.


plot_heatmap(df.pivot_table(index='Region',columns='Category',values='Sales',aggfunc='sum'),'Sales: Region vs Category')


# ### Q220. Create a heatmap showing profit by Sub-Category and Region.


plot_heatmap(df.pivot_table(index='Sub-Category',columns='Region',values='Profit',aggfunc='sum'),'Profit: Sub-category vs Region')


# ### Q221. Create a scatter plot showing Sales versus Profit.


plot_scatter(df['Sales'],df['Profit'],'Sales vs Profit','Sales','Profit')


# ### Q222. Create a scatter plot showing Discount versus Profit.


plot_scatter(df['Discount'],df['Profit'],'Discount vs Profit','Discount','Profit')


# ### Q223. Create a histogram showing the distribution of Sales.


plot_hist(df['Sales'],'Sales distribution','Sales')


# ### Q224. Create a histogram showing the distribution of Profit.


plot_hist(df['Profit'],'Profit distribution','Profit')


# ### Q225. Create a box plot showing sales distribution across categories.


df.boxplot(column='Sales',by='Category'); plt.title('Sales by category'); plt.suptitle(''); plt.xticks(rotation=20); plt.show()


# ### Q226. Create a box plot showing profit distribution across regions.


df.boxplot(column='Profit',by='Region'); plt.title('Profit by region'); plt.suptitle(''); plt.show()


# ### Q227. Create a stacked bar chart showing category-wise sales by region.


df.pivot_table(index='Region',columns='Category',values='Sales',aggfunc='sum').plot(kind='bar',stacked=True); plt.title('Category sales by region'); plt.ylabel('Sales'); plt.tight_layout(); plt.show()


# ### Q228. Create a count plot showing the number of orders by shipping mode.


df['Ship Mode'].value_counts().plot(kind='bar'); plt.title('Records by shipping mode'); plt.xticks(rotation=20); plt.show()


# ### Q229. Create a treemap showing category and sub-category sales distribution.


try:
 import squarify
 treemap_data=df.groupby(['Category','Sub-Category'])['Sales'].sum()
 squarify.plot(sizes=treemap_data.values,label=[' / '.join(x) for x in treemap_data.index],alpha=.8)
 plt.axis('off'); plt.title('Category and sub-category sales treemap'); plt.show()
except ImportError:
 print('Treemap ke liye pehle install karein: pip install squarify')


# ### Q230. Create a correlation heatmap for numerical columns.


plot_heatmap(df.select_dtypes(include=np.number).corr(),'Correlation heatmap')


# ## Section 13 — Advanced Business Intelligence


# ### Q231. Which products generate the highest revenue but contribute very little to overall profit?


display(product_summary().sort_values('Sales',ascending=False).head(25).query('`Profit Margin %` < 5'))


# ### Q232. Which products should the company consider discontinuing based on consistent losses?


display(df.groupby('Product Name').agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Loss_Rows=('Profit',lambda x:(x<0).sum())).query('Profit < 0').sort_values('Profit').head(20))


# ### Q233. Which categories have the highest sales growth?


cat_year=df.pivot_table(index='Year',columns='Category',values='Sales',aggfunc='sum'); display(cat_year.pct_change()*100)


# ### Q234. Which categories have the highest profit margins?


display(df.groupby('Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Margin=lambda x:x.Profit/x.Sales*100).sort_values('Margin',ascending=False))


# ### Q235. Does a higher sales volume necessarily result in higher profit?


print('Sales-profit correlation:',df[['Sales','Profit']].corr().iloc[0,1]); print('Higher sales do not guarantee higher profit; inspect margin and negative-profit rows.')


# ### Q236. Are high-discount products more likely to generate losses?


df['High Discount']=df['Discount']>0.2; display(df.groupby('High Discount').agg(Transactions=('Order ID','count'),Loss_Rate=('Profit',lambda x:(x<0).mean()*100),Avg_Profit=('Profit','mean')))


# ### Q237. Which customer segment generates the highest revenue per order?


aov=df.groupby('Segment').agg(Sales=('Sales','sum'),Orders=('Order ID','nunique')); display((aov.Sales/aov.Orders).sort_values(ascending=False))


# ### Q238. Which region has the best balance between sales and profitability?


display(df.groupby('Region').agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Margin=lambda x:x.Profit/x.Sales*100).sort_values('Margin',ascending=False))


# ### Q239. Which products are popular but financially unattractive?


display(product_summary().query('Sales > Sales.median() and Profit < 0').sort_values('Profit').head(20))


# ### Q240. Which customers contribute most to total company profit?


display(df.groupby('Customer Name')['Profit'].sum().nlargest(20))


# ### Q241. What percentage of total profit is generated by the top 20% of customers?


cs=df.groupby('Customer ID')['Profit'].sum().sort_values(ascending=False); top=cs.head(int(np.ceil(len(cs)*.2))).sum(); show(241,top/df['Profit'].sum()*100)


# ### Q242. What percentage of total sales is generated by the top 20% of products?


ps=df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False); top=ps.head(int(np.ceil(len(ps)*.2))).sum(); show(242,top/df['Sales'].sum()*100)


# ### Q243. Identify the most profitable combination of Region, Category and Segment.


show(243,df.groupby(['Region','Category','Segment'])['Profit'].sum().idxmax())


# ### Q244. Identify the least profitable combination of Region, Category and Segment.


show(244,df.groupby(['Region','Category','Segment'])['Profit'].sum().idxmin())


# ### Q245. Which shipping mode generates the highest profit per order?


o=df.groupby(['Order ID','Ship Mode']).agg(Profit=('Profit','sum')).reset_index(); display(o.groupby('Ship Mode')['Profit'].mean().sort_values(ascending=False))


# ### Q246. Are there specific months where the business consistently experiences losses?


monthly_profit=df.set_index('Order Date')['Profit'].resample('MS').sum(); display(monthly_profit[monthly_profit<0])


# ### Q247. Identify products that perform well in one region but poorly in another.


reg_prod=df.pivot_table(index='Product Name',columns='Region',values='Profit',aggfunc='sum'); display(reg_prod[(reg_prod.max(axis=1)>0)&(reg_prod.min(axis=1)<0)].head(30))


# ### Q248. Identify customer segments that prefer particular product categories.


display(pd.crosstab(df['Segment'],df['Category'],values=df['Sales'],aggfunc='sum').fillna(0))


# ### Q249. Determine whether discount policies should vary by product category.


display(df.groupby(['Category','Discount']).agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Margin=lambda x:x.Profit/x.Sales*100))


# ### Q250. Based on the complete analysis, recommend five strategies to improve business profitability.


print('1) Reduce discounts on loss-making items. 2) Promote high-margin products. 3) Review negative-profit products. 4) Target profitable customer segments and regions. 5) Track monthly sales and profit together.')


# ## Section 14 — Critical Thinking and Case Studies


# ### Q251. The company has high sales but relatively low profit. Investigate possible reasons using the dataset.


display(df.groupby('Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Discount=('Discount','mean')).assign(Margin=lambda x:x.Profit/x.Sales*100)); print('Investigate discounts, product mix, and high-sales loss-making items.')


# ### Q252. Furniture has high sales. Determine whether it is also the most profitable category.


display(df.groupby('Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Margin=lambda x:x.Profit/x.Sales*100))


# ### Q253. A product has generated $50,000 in sales but only $500 in profit. Explain its business performance.


print('Profit margin:',500/50000*100,'%')


# ### Q254. A product has generated $10,000 in sales and $3,000 in profit. Compare its profitability with the previous product.


print('Profit margin:',3000/10000*100,'% ; this product is substantially more profitable by margin than the previous example.')


# ### Q255. Identify five products that should receive more marketing investment.


display(product_summary().query('Profit > 0').sort_values('Profit Margin %',ascending=False).head(5))


# ### Q256. Identify five products for which discounts should be reduced.


display(df.groupby('Product Name').agg(Avg_Discount=('Discount','mean'),Profit=('Profit','sum')).sort_values('Avg_Discount',ascending=False).query('Profit < 0').head(5))


# ### Q257. Identify five customers who should be considered high-value customers.


display(customer_summary().sort_values('Profit',ascending=False).head(5))


# ### Q258. Identify geographical areas where the company should expand its business.


display(df.groupby(['State','Region']).agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Margin=lambda x:x.Profit/x.Sales*100).sort_values('Margin',ascending=False).head(15))


# ### Q259. Determine whether the company's sales growth is accompanied by profit growth.


display(df.groupby('Year').agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Sales_Growth=lambda x:x.Sales.pct_change()*100,Profit_Growth=lambda x:x.Profit.pct_change()*100))


# ### Q260. Develop a strategy to increase sales without significantly reducing profit margins.


print('Grow through high-margin product promotion, customer retention, targeted marketing, controlled category-specific discounts, and monthly profit-margin monitoring.')


# ## Section 15 — Mini Projects (Q261 onward)
# 
# The assignment lists eight mini-project choices without question numbers. The following starter project cells use the same dataset and helper functions.


# ### Project 1 — Sales Performance Dashboard


kpis = pd.Series({'Total Sales':df.Sales.sum(),'Total Profit':df.Profit.sum(),'Orders':df['Order ID'].nunique(),'Customers':df['Customer ID'].nunique(),'Profit Margin %':df.Profit.sum()/df.Sales.sum()*100})
display(kpis.to_frame('Value'))
display(df.groupby('Category').agg(Sales=('Sales','sum'),Profit=('Profit','sum')))
plot_group_bar(df.groupby('Category')[['Sales','Profit']].sum(),'Dashboard: Category performance')


# ### Project 2 — Product Profitability Report


display(product_summary().sort_values('Profit',ascending=False).head(10))
display(product_summary().sort_values('Profit').head(10))


# ### Project 3 — Customer Analysis


display(customer_summary().sort_values('Profit',ascending=False).head(10))
plot_bar(customer_summary()['Sales'].nlargest(10),'Top customers by sales',horizontal=True)


# ### Project 4 — Regional Sales Analysis


display(df.groupby(['Region','State']).agg(Sales=('Sales','sum'),Profit=('Profit','sum')).sort_values('Sales',ascending=False).head(20))


# ### Project 5 — Discount Optimization


display(df.groupby(['Category','Discount']).agg(Sales=('Sales','sum'),Profit=('Profit','sum')).assign(Margin=lambda x:x.Profit/x.Sales*100))
plot_scatter(df.Discount,df.Profit,'Discount optimization','Discount','Profit')


# ### Project 6 — Time-Series Analysis


monthly=df.set_index('Order Date').resample('MS')[['Sales','Profit']].sum(); display(monthly); monthly.plot(subplots=True,figsize=(12,7)); plt.tight_layout(); plt.show()


# ### Project 7 — Business Performance Report


report = df.groupby('Region').agg(Sales=('Sales','sum'),Profit=('Profit','sum'),Orders=('Order ID','nunique')).assign(Margin=lambda x:x.Profit/x.Sales*100)
display(report.sort_values('Profit',ascending=False))
print('Overall margin:',df.Profit.sum()/df.Sales.sum()*100,'%')

