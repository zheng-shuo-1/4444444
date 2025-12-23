
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, dayofmonth, count, when, round
from pyspark.sql.types import StringType, IntegerType
import sys
import os

def main():
    INPUT_FILE_PATH = "/mnt/ccf_offline_stage1_train.csv"  
    if not os.path.exists(INPUT_FILE_PATH):
        print(f"[ERROR] 输入文件不存在：{INPUT_FILE_PATH}", file=sys.stderr)
        sys.exit(1)

    spark = SparkSession.builder \
        .appName("CouponTimeDistribution_SparkSQL") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")  
    print("[INFO] SparkSession 初始化成功")

    try:
        offline_df = spark.read.csv(
            path=INPUT_FILE_PATH,
            header=True,
            inferSchema=True,
            encoding="utf-8"
        )
        valid_use_df = offline_df.filter(
            (col("Coupon_id").isNotNull()) & 
            (col("Coupon_id") != "") & 
            (col("Date").isNotNull()) & 
            (col("Date") != "")
        )
        valid_use_df.createOrReplaceTempView("coupon_use_data")
        print(f"[INFO] 有效用券记录数：{valid_use_df.count()}")
        time_segment_df = spark.sql("""
            SELECT 
                Coupon_id,
                CASE 
                    WHEN DAYOFMONTH(TO_DATE(Date, 'yyyyMMdd')) BETWEEN 1 AND 10 THEN '上旬'
                    WHEN DAYOFMONTH(TO_DATE(Date, 'yyyyMMdd')) BETWEEN 11 AND 20 THEN '中旬'
                    ELSE '下旬' 
                END AS time_segment,
                COUNT(*) AS use_count  
            FROM coupon_use_data
            GROUP BY Coupon_id, time_segment
        """)
        time_segment_df.createOrReplaceTempView("time_segment_data")

       
        total_use_df = spark.sql("""
            SELECT 
                Coupon_id,
                COUNT(*) AS total_count  
            FROM coupon_use_data
            GROUP BY Coupon_id
        """)
        total_use_df.createOrReplaceTempView("total_use_data")

        
        result_df = spark.sql("""
            SELECT 
                t1.Coupon_id,
                
                ROUND(COALESCE(SUM(CASE WHEN t1.time_segment = '上旬' THEN t1.use_count END), 0) / t2.total_count, 4) AS early_month_prob,
              
                ROUND(COALESCE(SUM(CASE WHEN t1.time_segment = '中旬' THEN t1.use_count END), 0) / t2.total_count, 4) AS mid_month_prob,
               
                ROUND(COALESCE(SUM(CASE WHEN t1.time_segment = '下旬' THEN t1.use_count END), 0) / t2.total_count, 4) AS late_month_prob
            FROM time_segment_data t1
            JOIN total_use_data t2 ON t1.Coupon_id = t2.Coupon_id
            GROUP BY t1.Coupon_id, t2.total_count
            ORDER BY t1.Coupon_id 
        """)

       
        print("\n" + "=" * 80)
        print("前10行结果（格式：<Coupon_id> <上旬概率> <中旬概率> <下旬概率>）")
        print("=" * 80)
        result_df.show(10, truncate=False)  # truncate=False 不截断长字段

        output_path = "/mnt/coupon_time_distribution_result"
        if os.path.exists(output_path):
            import shutil
            shutil.rmtree(output_path)
        result_df.write.csv(
            path=output_path,
            header=True,
            mode="overwrite",
            encoding="utf-8"
        )
        print(f"\n[INFO] 完整结果已保存至：{output_path}")

        total_coupon_types = result_df.count()
        print(f"\n[INFO] 统计完成！汇总信息：")
        print(f" - 有效统计的优惠券类型数：{total_coupon_types}")
        print(f" - 结果格式：Coupon_id early_month_prob mid_month_prob late_month_prob")
        print(f" - 概率精度：保留4位小数，三时段概率和为1.0")

    except Exception as e:
        print(f"[ERROR] 程序运行异常：{str(e)}", file=sys.stderr)
        raise
    finally:
    
        spark.stop()
        print(f"\n[INFO] SparkSession 已关闭，程序结束")

if __name__ == "__main__":
    main()
