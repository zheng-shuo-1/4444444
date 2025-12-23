
from pyspark import SparkConf, SparkContext
import sys
import os

def main():
    INPUT_FILE_PATH = "/mnt/ccf_offline_stage1_train.csv"  
    OUTPUT_DIR_PATH = "/mnt/online_consumption_table"    
    if not os.path.exists(INPUT_FILE_PATH):
        print(f"[ERROR] 输入文件不存在：{INPUT_FILE_PATH}", file=sys.stderr)
        sys.exit(1)

    if os.path.exists(OUTPUT_DIR_PATH):
        print(f"[ERROR] 输出目录已存在，请删除后重新运行：{OUTPUT_DIR_PATH}", file=sys.stderr)
        sys.exit(1)
   
    try:
        conf = SparkConf() \
            .setAppName("MerchantCouponAnalysis_RDD") \
            .setMaster("local[*]")  # 本地模式：使用所有CPU核心；集群运行时删除此行
        sc = SparkContext(conf=conf)
        sc.setLogLevel("WARN")  # 仅输出警告及错误日志，减少冗余输出
        print("[INFO] SparkContext初始化成功，开始执行分析任务")
    except Exception as e:
        print(f"[ERROR] SparkContext初始化失败：{str(e)}", file=sys.stderr)
        sys.exit(1)

    try:
        # 2. 读取数据集并过滤表头
        raw_rdd = sc.textFile(INPUT_FILE_PATH)
        header = raw_rdd.first()  # 获取表头（格式：user_id,merchant_id,coupon_id,...）
        data_rdd = raw_rdd.filter(lambda line: line != header)  # 排除表头，保留数据行
        total_data_rows = data_rdd.count()
        print(f"[INFO] 数据集读取完成，总数据行数：{total_data_rows}（已排除表头）")

        # 3. 数据清洗与样本分类（核心逻辑）
        # 步骤：分割字段 → 提取关键信息 → 标记样本类型 → 按商家ID聚合
        merchant_sample_rdd = data_rdd \
            # 按逗号分割字段，处理空行和异常字段（确保至少6个核心字段）
            .map(lambda line: line.strip().split(",")) \
            .filter(lambda fields: len(fields) >= 6) \
            # 提取商家ID、优惠券ID、消费日期（字段索引按实际表头确认）
            .map(lambda fields: (
                fields[1].strip(),  # merchant_id（索引1）
                fields[2].strip(),  # coupon_id（索引2）
                fields[5].strip()   # date（消费日期，索引5）
            )) \
            # 标记样本类型：(merchant_id, (负样本数, 普通消费数, 正样本数))
            .map(lambda x: (
                x[0] if x[0] != "" else "未知商家",  # 处理空商家ID
                1 if (x[2] == "" and x[1] != "") else 0,  # 负样本：有券无日期
                1 if (x[2] != "" and x[1] == "") else 0,  # 普通消费：有日期无券
                1 if (x[2] != "" and x[1] != "") else 0   # 正样本：有日期有券
            )) \
            # 按商家ID聚合，累加各样本数量
            .reduceByKey(lambda a, b: (
                a[0] + b[0],  
                a[1] + b[1],  
                a[2] + b[2]  
            ))

        sorted_merchant_rdd = merchant_sample_rdd \
            .map(lambda x: (
                int(x[0]) if x[0].isdigit() else x[0],  
                x[1][0], x[1][1], x[1][2]
            )) \
            .sortByKey(ascending=True) \
            .map(lambda x: f"{x[0]} {x[1]} {x[2]} {x[3]}")

        
        sorted_merchant_rdd.saveAsTextFile(OUTPUT_DIR_PATH)
        total_merchants = sorted_merchant_rdd.count()
        print(f"[INFO] 结果保存完成！输出目录：{OUTPUT_DIR_PATH}，统计商家总数：{total_merchants}")

       
        print("\n" + "=" * 70)
        print("前10行结果（格式：<Merchant_id> <负样本数量> <普通消费数量> <正样本数量>）")
        print("=" * 70)
        top10_results = sorted_merchant_rdd.take(10)
        for idx, result in enumerate(top10_results, 1):
            print(f"{idx:2d}. {result}")
        print("=" * 70)

    
        print(f"\n[INFO] 任务执行完成！汇总信息：")
        print(f" - 输入文件：{INPUT_FILE_PATH}")
        print(f" - 输出目录：{OUTPUT_DIR_PATH}")
        print(f" - 统计商家数：{total_merchants}")
        print(f" - 结果格式：符合要求（Merchant_id 负样本 普通消费 正样本）")

    except Exception as e:
        print(f"[ERROR] 任务执行异常：{str(e)}", file=sys.stderr)
        raise 
    finally:
       
        if 'sc' in locals() and not sc.isStopped():
            sc.stop()
            print(f"\n[INFO] SparkContext已关闭，程序退出")

if __name__ == "__main__":
    main()